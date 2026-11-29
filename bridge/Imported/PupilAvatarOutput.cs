using System;
using System.Threading;
using VRCFaceTracking;
using VRCFaceTracking.Core.Params.DataTypes;

namespace Baballonia.Services.IntegratedVrcft;

/// <summary>Session-only normalized dilation override; never pretends to measure millimeters.</summary>
public static class PupilAvatarOutput
{
    private sealed record Sample(float Value, double Time);
    private static Sample? _sample;
    private static int _enabled, _available;
    private static string _status = "Waiting for the built-in bridge and a compatible avatar.";
    private static bool _installed;
    public static bool Available => Volatile.Read(ref _available) != 0;
    public static string Status => Volatile.Read(ref _status);
    public static bool Enabled => Volatile.Read(ref _enabled) != 0;
    public static void Enable(bool enabled)
    {
        Volatile.Write(ref _sample, null);
        Volatile.Write(ref _enabled, enabled ? 1 : 0);
    }
    public static void Update(double value, double time)
    {
        if (double.IsFinite(value) && double.IsFinite(time))
            Volatile.Write(ref _sample, new Sample((float)Math.Clamp(value, 0, 1), time));
    }
    public static float Read(float original, double now)
    {
        if (!Enabled) return original;
        return FreshSample(now) ?? .5f;
    }
    internal static float? FreshSample(double now)
    {
        if (!Enabled) return null;
        var sample = Volatile.Read(ref _sample);
        return sample != null && now >= sample.Time && now - sample.Time <= .5 ? sample.Value : null;
    }
    public static bool IsDilation(string name) => name is "v2/PupilDilation" or "EyesDilation";

    // Preserve the converter's avatar discovery, prefixes, bool and binary handling.
    // Only its two normalized-dilation getters change; diameter and all expression getters stay intact.
    public static void InstallMappings()
    {
        if (_installed) return;
        for (int i = 0; i < UnifiedTracking.AllParameters.Length; i++)
        {
            var old = UnifiedTracking.AllParameters[i];
            foreach (var (name, _) in old.GetParamNames())
            {
                if (!IsDilation(name)) continue;
                old.ResetParam([]);
                UnifiedTracking.AllParameters[i] = new EParam(name,
                    data => Read(data.Eye.Combined().PupilDiameter_MM, PupilPreviewSource.Now));
                break;
            }
        }
        _installed = true;
    }
    public static void SetAvailability(bool available, string status)
    {
        Volatile.Write(ref _available, available ? 1 : 0);
        Volatile.Write(ref _status, status);
        if (!available) Enable(false);
    }
}
