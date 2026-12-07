using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.NetworkInformation;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Extensions = VRC.OSCQuery.Extensions;
using VRC.OSCQuery;
using VRCFaceTracking.Core.Contracts;
using VRCFaceTracking.Core.OSC.Query;

namespace Baballonia.Services.IntegratedVrcft;

/// <summary>Read VRChat's live OSCQuery tree; cached file timestamps cannot identify its active avatar.</summary>
public sealed class ActiveAvatarSource : IDisposable
{
    private readonly OSCQueryService _discovery;
    private readonly ConcurrentDictionary<string, Uri> _endpoints = new();
    private string? _preferredEndpoint;
    private readonly HttpClient _http = new(new HttpClientHandler { UseProxy = false, AllowAutoRedirect = false })
    { Timeout = TimeSpan.FromSeconds(2), MaxResponseContentBufferSize = 2 * 1024 * 1024 };
    private readonly IPAddress[] _localAddresses = NetworkInterface.GetAllNetworkInterfaces()
        .SelectMany(n => n.GetIPProperties().UnicastAddresses).Select(a => a.Address).ToArray();

    public ActiveAvatarSource(IDiscovery? discovery = null)
    {
        // Discovery only: no advertised OSC receiver or fixed port competing with standalone VRCFT.
        _discovery = new OSCQueryServiceBuilder().WithDiscovery(discovery ?? new MeaModDiscovery())
            .WithHostIP(IPAddress.Loopback).WithTcpPort(Extensions.GetAvailableTcpPort())
            .WithUdpPort(Extensions.GetAvailableUdpPort()).WithServiceName("Baballonia-Bridge").Build();
        _discovery.OnOscQueryServiceAdded += Found;
    }

    private void Found(OSCQueryServiceProfile profile)
    {
        if (profile.name is not { } name || !name.StartsWith("VRChat-Client-", StringComparison.Ordinal)) return;
        if (!IPAddress.IsLoopback(profile.address) && !_localAddresses.Contains(profile.address)) return;
        _endpoints[name] = new UriBuilder("http", profile.address.ToString(), profile.port, "avatar").Uri;
    }

    public async Task<AvatarSnapshot?> ReadAsync(CancellationToken ct)
    {
        // An already reachable VRChat client can report avatar, mode and port
        // changes directly. Multicast discovery is only needed to find a client.
        Uri? tried = null;
        if (_preferredEndpoint is { } preferred && _endpoints.TryGetValue(preferred, out tried))
        {
            var live = await ReadEndpoint(tried, ct);
            if (live != null) return live;
        }

        _discovery.RefreshServices();
        // Discovery can finish before the constructor attaches its event handler.
        foreach (var profile in _discovery.GetOSCQueryServices()) Found(profile);
        foreach (var endpoint in _endpoints.ToArray().OrderByDescending(e => e.Key == _preferredEndpoint))
        {
            if (endpoint.Value == tried) continue;
            var snapshot = await ReadEndpoint(endpoint.Value, ct);
            if (snapshot != null)
            {
                _preferredEndpoint = endpoint.Key;
                return snapshot;
            }
        }
        return null;
    }

    private async Task<AvatarSnapshot?> ReadEndpoint(Uri endpoint, CancellationToken ct)
    {
        try
        {
            var host = await _http.GetStringAsync(new Uri(endpoint, "/?HOST_INFO"), ct);
            var target = ParseTarget(host, IPAddress.Parse(endpoint.Host));
            var json = await _http.GetStringAsync(endpoint, ct);
            return Parse(json) with { Target = target };
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested) { throw; }
        // A failed query can be transient. Try other clients and keep polling.
        catch (Exception) { return null; }
    }

    public static AvatarSnapshot Parse(string json)
    {
        var node = JsonConvert.DeserializeObject<OscQueryNode>(json)
                   ?? throw new FormatException("Missing avatar tree");
        var native = node.Contents != null && node.Contents.TryGetValue("avatarfullfacetracking", out var fullFace)
            && fullFace.Value is { Length: > 0 } && fullFace.Value[0] is true;
        if (native && !node.Contents!.ContainsKey("parameters"))
            node.Contents["parameters"] = new OscQueryNode("/avatar/parameters")
                { Contents = new Dictionary<string, OscQueryNode>() };
        var info = new OscQueryAvatarInfo(node);
        if (string.IsNullOrWhiteSpace(info.Id) || info.Id == "Unknown" || info.Parameters == null)
            throw new FormatException("Incomplete active avatar tree");
        var sync=new Dictionary<string,bool>();
        foreach(var entry in JObject.Parse(json).DescendantsAndSelf().OfType<JObject>())
        {
            var path=(string?)entry["FULL_PATH"];
            if(path?.EndsWith("EyeSync",StringComparison.OrdinalIgnoreCase)==true && entry["VALUE"] is JArray values && values.First?.Type==JTokenType.Boolean)
                sync[path]=values.First.Value<bool>();
        }
        return new AvatarSnapshot(info.Id, info.Parameters) { FullFaceTracking = native, EyeSyncValues=sync };
    }

    public static IPEndPoint ParseTarget(string json, IPAddress hostAddress)
    {
        var host = JObject.Parse(json);
        var port = (int?)host["OSC_PORT"] ?? 9000;
        var transport = (string?)host["OSC_TRANSPORT"];
        if (port is < 1 or > 65535 || (transport != null && transport != "UDP"))
            throw new FormatException("Invalid VRChat OSC destination");
        // The discovered service has already been restricted to this machine.
        return new IPEndPoint(hostAddress, port);
    }

    public void Dispose() { _discovery.OnOscQueryServiceAdded -= Found; _discovery.Dispose(); _http.Dispose(); }
}

public sealed record AvatarSnapshot(string Id, IParameterDefinition[] Parameters)
{
    public IPEndPoint Target { get; init; } = new(IPAddress.Loopback, 9000);
    public bool FullFaceTracking { get; init; }
    public IReadOnlyDictionary<string,bool> EyeSyncValues { get; init; } = new Dictionary<string,bool>();
    // Ignore live VALUES; only identity, names and types determine routing.
    public string Signature => Target + "\n" + Id + "\n" + FullFaceTracking + "\n" + string.Join("\n", Parameters
        .Select(p => p.Address + "|" + p.Type.FullName).OrderBy(p => p, StringComparer.Ordinal));
}
