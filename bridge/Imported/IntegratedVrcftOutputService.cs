using Baballonia.Contracts;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using System;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Threading.Tasks;
using VRCFaceTracking;
using VRCFaceTracking.Baballonia;
using VRCFaceTracking.Core;
using VRCFaceTracking.Core.Contracts;
using VRCFaceTracking.Core.Library;
using VRCFaceTracking.Core.Params.Data;
using VrcftParameterSender = VRCFaceTracking.Core.Services.ParameterSenderService;

namespace Baballonia.Services.IntegratedVrcft;

/// <summary>Embed the Babble adapter and VRCFT's legacy/unified parameter conversion.</summary>
public sealed class IntegratedVrcftOutputService(
    ILocalSettingsService localSettings,
    ILogger<IntegratedVrcftOutputService> logger,
    ILogger<UnifiedTrackingMutator> mutatorLogger,
    ILogger<BabbleOsc> babbleOscLogger,
    Func<ActiveAvatarSource>? avatarSourceFactory = null) : BackgroundService
{
    public const string EnabledSetting = "VRC_BuiltInBridgeEnabled";
    private BabbleOsc? _adapter;
    private Socket? _socket;
    private ActiveAvatarSource? _avatarSource;
    private Task<AvatarSnapshot?>? _avatarRequest;
    private CancellationTokenSource? _avatarCancellation;
    private string? _avatarSignature;
    private bool _fullFaceTracking;
    private long _nextInitializeAttempt, _nextAvatarPoll, _lastAvatarSuccess;
    private readonly byte[] _sendBuffer = new byte[4096];
    private readonly TrackingTiming _outputTiming = new();
    private long _sentUpdates;
    private long _nativeEyeChanges, _nativeMouthChanges, _avatarTimeouts;
    private readonly byte[] _previousNative = new byte[FullFaceOscEncoder.PayloadLength];

    internal string TimingSnapshot()
    {
        var adapter = _adapter;
        var received = adapter == null ? 0 : Interlocked.Read(ref adapter.ReceivedPackets);
        return $"received={received} sentUpdates={Interlocked.Read(ref _sentUpdates)} " +
               $"eyeGaps100ms={adapter?.EyeInput.Pauses ?? 0} faceGaps100ms={adapter?.FaceInput.Pauses ?? 0} " +
               $"maxEyeInputGapMs={adapter?.EyeInput.MaxGapMs ?? 0} maxFaceInputGapMs={adapter?.FaceInput.MaxGapMs ?? 0} maxSendGapMs={_outputTiming.MaxGapMs} " +
               $"nativeEyeChanges={Interlocked.Read(ref _nativeEyeChanges)} nativeMouthChanges={Interlocked.Read(ref _nativeMouthChanges)} avatarTimeouts={Interlocked.Read(ref _avatarTimeouts)} " +
               $"sendGaps100ms={_outputTiming.Pauses} avatarConnected={_avatarSignature != null} " +
               $"gcPauseMs={(long)GC.GetTotalPauseDuration().TotalMilliseconds}";
    }

    private void SentUpdate()
    {
        _outputTiming.Record(Environment.TickCount64);
        Interlocked.Increment(ref _sentUpdates);
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        try
        {
            while (!stoppingToken.IsCancellationRequested)
            {
                if (!localSettings.ReadSetting(EnabledSetting, true))
                {
                    await StopBridge();
                    await Task.Delay(100, stoppingToken);
                    continue;
                }
                if (_adapter == null && Environment.TickCount64 >= _nextInitializeAttempt)
                    await Initialize(stoppingToken);
                if (_adapter != null)
                {
                    try
                    {
                        await RefreshAvatar();
                        var eyesActive = _adapter.EyesActive;
                        var faceActive = _adapter.FaceActive;
                        UnifiedLibManager.SetEmbeddedTrackingState(eyesActive, faceActive);
                        if (_fullFaceTracking && _socket != null && _avatarSignature != null)
                        {
                            // Native expressions stay active in both gaze modes.
                            var data = MutatePreservingEyeControls();
                            var pupil = PupilAvatarOutput.FreshSample(PupilPreviewSource.Now);
                            var length = FullFaceOscEncoder.Encode(data, _sendBuffer, pupil, eyesActive, faceActive);
                            await _socket.SendAsync(_sendBuffer.AsMemory(0, length), SocketFlags.None, stoppingToken);
                            CountNativeChanges();
                            SentUpdate();
                            if (eyesActive)
                            {
                                var gazeLength = _adapter.DirectGaze.Take(_sendBuffer, Environment.TickCount64);
                                if (gazeLength > 0)
                                    await _socket.SendAsync(_sendBuffer.AsMemory(0, gazeLength), SocketFlags.None, stoppingToken);
                            }
                        }
                        else
                        {
                            UnifiedTracking.OnUnifiedDataUpdated.Invoke(MutatePreservingEyeControls());
                            await SendToVrchat(VrcftParameterSender.DrainQueuedMessages(), stoppingToken);
                        }
                    }
                    catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested) { break; }
                    catch (Exception ex) { logger.LogWarning(ex, "Integrated VRCFT update failed"); }
                }
                await Task.Delay(10, stoppingToken);
            }
        }
        catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested) { }
        finally
        {
            await StopBridge();
        }
    }

    private void CountNativeChanges()
    {
        var current = _sendBuffer.AsSpan(FullFaceOscEncoder.PayloadOffset, FullFaceOscEncoder.PayloadLength);
        int mouth = FullFaceOscEncoder.FirstMouthCameraKey;
        if (!current[..mouth].SequenceEqual(_previousNative.AsSpan(0, mouth)))
            Interlocked.Increment(ref _nativeEyeChanges);
        if (!current[mouth..].SequenceEqual(_previousNative.AsSpan(mouth)))
            Interlocked.Increment(ref _nativeMouthChanges);
        current.CopyTo(_previousNative);
    }

    private async Task Initialize(CancellationToken ct)
    {
        try
        {
            new UnifiedTrackingMutator(mutatorLogger, new VrcftSettingsReader()).Load();
            ApplyParameters(Array.Empty<IParameterDefinition>());
            _avatarCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct);
            _avatarSource = avatarSourceFactory?.Invoke() ?? new ActiveAvatarSource();
            _adapter = new BabbleOsc(babbleOscLogger,
                localSettings.ReadSetting("OSCAddress", "127.0.0.1"),
                localSettings.ReadSetting("OSCOutPort", 8888),
                localSettings.ReadSetting("AppSettings_OSCPrefix", "") ?? "");
            _nextAvatarPoll = 0;
            logger.LogInformation("Built-in VRCFT enabled; waiting for live VRChat avatar parameters");
        }
        catch (Exception ex)
        {
            logger.LogError(ex, "Could not start built-in VRCFT. Close standalone VRCFaceTracking first.");
            _nextInitializeAttempt = Environment.TickCount64 + 5000;
            await StopBridge();
        }
    }

    public static UnifiedTrackingData MutatePreservingEyeControls()
    {
        // Keep the imported face mutations. The new eye stream has already
        // been coordinated, ranged and filtered in ViewBeyond.
        var original=UnifiedTracking.Data;
        var result=UnifiedTracking.Mutator.MutateData(original);
        if(!ReferenceEquals(result,original))
        {
            result.Eye.CopyPropertiesOf(original.Eye);
            foreach(var shape in new[]{
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.EyeWideLeft,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.EyeWideRight,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.EyeSquintLeft,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.EyeSquintRight,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.BrowInnerUpLeft,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.BrowInnerUpRight,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.BrowOuterUpLeft,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.BrowOuterUpRight,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.BrowLowererLeft,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.BrowLowererRight,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.BrowPinchLeft,
                VRCFaceTracking.Core.Params.Expressions.UnifiedExpressions.BrowPinchRight})
                result.Shapes[(int)shape].Weight=original.Shapes[(int)shape].Weight;
        }
        return result;
    }

    // Applying mappings and generating output happen on this one loop, never on discovery callbacks.
    private async Task RefreshAvatar()
    {
        if (_avatarRequest is { IsCompleted: true })
        {
            var request = _avatarRequest;
            _avatarRequest = null;
            var snapshot = await request;
            if (snapshot != null)
            {
                _lastAvatarSuccess = Environment.TickCount64;
                if (snapshot.Signature != _avatarSignature)
                {
                    var socket = new Socket(snapshot.Target.AddressFamily, SocketType.Dgram, ProtocolType.Udp);
                    try { socket.Connect(snapshot.Target); }
                    catch { socket.Dispose(); throw; }
                    _socket?.Dispose();
                    _socket = socket;
                    var count = ApplyParameters(snapshot.FullFaceTracking ? Array.Empty<IParameterDefinition>() : snapshot.Parameters);
                    _fullFaceTracking = snapshot.FullFaceTracking;
                    _adapter?.DirectGaze.Clear();
                    if (_fullFaceTracking)
                        PupilAvatarOutput.SetAvailability(true, "Native pupil output follows the avatar's pupil mappings.");
                    _avatarSignature = snapshot.Signature;
                    logger.LogInformation("Active avatar {Avatar}: mapped {Count} VRCFT parameters; destination {Target}", snapshot.Id, count, snapshot.Target);
                    logger.LogInformation("Avatar output mode: {Mode}", _fullFaceTracking ? "native full-face v1" : "legacy/Unified parameters");
                }
            }
        }
        var now = Environment.TickCount64;
        if (_avatarSignature != null && now - _lastAvatarSuccess > 5000)
        {
            Interlocked.Increment(ref _avatarTimeouts);
            ApplyParameters(Array.Empty<IParameterDefinition>());
            _avatarSignature = null;
            _fullFaceTracking = false;
            logger.LogWarning("Live VRChat avatar unavailable; cleared old avatar mappings");
        }
        if (_avatarRequest == null && now >= _nextAvatarPoll && _avatarSource != null)
        {
            _nextAvatarPoll = now + 1000;
            var source = _avatarSource;
            var token = _avatarCancellation!.Token;
            // Discovery refresh and enumeration run synchronously before the first HTTP await.
            _avatarRequest = Task.Run(() => source.ReadAsync(token), token);
        }
    }

    public static int ApplyParameters(IParameterDefinition[] parameters)
    {
        VrcftParameterSender.AllParametersRelevantStatic = false;
        PupilAvatarOutput.InstallMappings();
        VrcftParameterSender.Clear();
        var count = 0;
        var pupilCount = 0;
        foreach (var parameter in UnifiedTracking.AllParameters)
        {
            var mapped = parameter.ResetParam(parameters).Length;
            count += mapped;
            if (System.Linq.Enumerable.Any(parameter.GetParamNames(), p => PupilAvatarOutput.IsDilation(p.Item1)))
                pupilCount += mapped;
        }
        PupilAvatarOutput.SetAvailability(pupilCount > 0, pupilCount > 0
            ? "Avatar supports dilation through the built-in bridge."
            : "No compatible dilation parameter found. Use a pupil-enabled avatar and the built-in bridge.");
        // ResetParam can enqueue send-on-load bits while their address/value is still being reset.
        // Drop those and let the first tracking update emit fresh values at the new addresses.
        VrcftParameterSender.Clear();
        return count;
    }

    private async Task SendToVrchat(VRCFaceTracking.Core.OSC.OscMessage[] messages, CancellationToken ct)
    {
        if (_socket == null || _avatarSignature == null) return;
        bool sent = false;
        foreach (var message in messages)
        {
            var length = await message.Encode(_sendBuffer, ct);
            if (length is > 0 and <= 4096)
            {
                await _socket.SendAsync(_sendBuffer.AsMemory(0, length), SocketFlags.None, ct);
                sent = true;
            }
        }
        if (sent) SentUpdate();
    }

    private async Task StopBridge()
    {
        PupilAvatarOutput.SetAvailability(false, "Built-in bridge is off. Pupil avatar test requires it.");
        if (_adapter == null && _socket == null && _avatarSource == null && _avatarCancellation == null) return;
        _avatarCancellation?.Cancel();
        if (_avatarRequest != null)
        {
            try { await _avatarRequest; } catch (Exception) { }
            _avatarRequest = null;
        }
        _avatarSource?.Dispose(); _avatarSource = null;
        _avatarCancellation?.Dispose(); _avatarCancellation = null;
        _adapter?.Teardown(); _adapter = null; // Releases port 8888 for standalone VRCFT.
        _socket?.Dispose(); _socket = null;
        ApplyParameters(Array.Empty<IParameterDefinition>());
        _avatarSignature = null;
        _fullFaceTracking = false;
        UnifiedLibManager.SetEmbeddedTrackingState(false, false);
        logger.LogInformation("Built-in VRCFT disabled; raw Babble output remains available on its configured port");
    }
}
