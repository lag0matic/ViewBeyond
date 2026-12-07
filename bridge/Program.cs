using System.Text.Json;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using Baballonia.Contracts;
using Baballonia.Services.IntegratedVrcft;
using Microsoft.Extensions.Logging;
using VRCFaceTracking;
using VRCFaceTracking.Baballonia;
using VRCFaceTracking.Core;
using VRCFaceTracking.Core.Params.Data;

namespace Baballonia
{
    public static class Utils
    {
        public static string ProfileDirectory { get; set; } = "";
        public static bool IsPortable => true;
        public static string PortableDataDirectory => ProfileDirectory;
    }
    public static class PupilPreviewSource
    {
        public static double Now => (double)Stopwatch.GetTimestamp()/Stopwatch.Frequency;
    }
}

internal sealed class ImportedSettings : ILocalSettingsService
{
    private readonly Dictionary<string,JsonElement> values;
    public ImportedSettings(string path)
    {
        values=File.Exists(path)
            ? JsonSerializer.Deserialize<Dictionary<string,JsonElement>>(File.ReadAllText(path)) ?? []
            : [];
        var profile=JsonDocument.Parse(File.ReadAllText(Path.Combine(Path.GetDirectoryName(path)!,"profile.json"))).RootElement;
        var output=profile.GetProperty("output");
        values["OSCAddress"]=output.GetProperty("address");values["OSCOutPort"]=output.GetProperty("port");
        values["AppSettings_OSCPrefix"]=output.GetProperty("prefix");
    }
    public T ReadSetting<T>(string key,T? defaultValue=default,bool forceLocal=false)
    {
        if(key==IntegratedVrcftOutputService.EnabledSetting) return (T)(object)true;
        return values.TryGetValue(key,out var value)?value.Deserialize<T>()!:defaultValue!;
    }
    public void SaveSetting<T>(string key,T value,bool forceLocal=false) { }
    public void Save(object target) { }
    public void Load(object target) { }
    public void ForceSave() { }
}

internal static class Program
{
    private static async Task Main(string[] args)
    {
        if(args.Length<2 || args[0]!="--profile") throw new ArgumentException("Use --profile <imported face directory> [--self-test]");
        Baballonia.Utils.ProfileDirectory=Path.GetFullPath(args[1]);
        if(args.Contains("--inspect-avatar")) { await AvatarInspect.Run();return; }
        if(args.Contains("--test-adapter")) { await AdapterCheck.Run();return; }
        if(args.Contains("--self-test"))
        {
            var data=new VRCFaceTracking.Core.Params.Data.UnifiedTrackingData();
            var packet=new byte[FullFaceOscEncoder.PacketLength];
            if(FullFaceOscEncoder.Encode(data,packet)!=132)throw new Exception("Invalid native face packet");
            Console.WriteLine("SELF_TEST_OK: native full-face encoder loaded; no ports, cameras or avatar discovery started.");
            return;
        }
        var settings=new ImportedSettings(Path.Combine(Baballonia.Utils.ProfileDirectory,"source-settings.json"));
        // Detect a conflicting existing Baballonia/VRCFT receiver before starting.
        using(var probe=new Socket(AddressFamily.InterNetwork,SocketType.Dgram,ProtocolType.Udp))
        {
            probe.ExclusiveAddressUse=true;
            probe.Bind(new IPEndPoint(IPAddress.Parse(settings.ReadSetting("OSCAddress","127.0.0.1")),settings.ReadSetting("OSCOutPort",8888)));
        }
        using var loggers=LoggerFactory.Create(builder=>builder.AddSimpleConsole(options=>options.SingleLine=true).SetMinimumLevel(LogLevel.Information));
        using var service=new IntegratedVrcftOutputService(settings,loggers.CreateLogger<IntegratedVrcftOutputService>(),
            loggers.CreateLogger<UnifiedTrackingMutator>(),loggers.CreateLogger<BabbleOsc>());
        await service.StartAsync(CancellationToken.None);
        using var healthStop = new CancellationTokenSource();
        var health = TrackingTiming.WriteLog(Baballonia.Utils.ProfileDirectory, service.TimingSnapshot, healthStop.Token);
        Console.WriteLine("BRIDGE_READY");
        try { while(await Console.In.ReadLineAsync() is { } line && line!="STOP") { } }
        finally
        {
            healthStop.Cancel();
            using var stop=new CancellationTokenSource(TimeSpan.FromSeconds(5));
            await service.StopAsync(stop.Token);
            await health;
        }
    }
}
