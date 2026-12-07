using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Buffers.Binary;
using Microsoft.Extensions.Logging.Abstractions;
using VRCFaceTracking;
using VRCFaceTracking.Baballonia;
using VRCFaceTracking.Core.Params.Expressions;
using Baballonia.Services.IntegratedVrcft;

internal static class AdapterCheck
{
    private static void CheckDirectGaze()
    {
        var gaze = new DirectGaze("/vb-test");
        int tag = ("/vb-test/viewbeyond/directGaze".Length + 4) & ~3;
        byte[] frame = new byte[tag + 8 + 16];
        "/vb-test/viewbeyond/directGaze"u8.CopyTo(frame);
        ",ffff"u8.CopyTo(frame.AsSpan(tag));
        float[] angles = [-12, 19, 7, -16];
        for (int i=0;i<4;i++) BinaryPrimitives.WriteSingleBigEndian(frame.AsSpan(tag+8+4*i),angles[i]);
        byte[] output = new byte[128];
        if (!gaze.Receive(frame,1000) || gaze.Take(output,1251)!=0)
            throw new Exception("Stale direct gaze retained");
        gaze.Receive(frame,2000);
        int length=gaze.Take(output,2001);
        if(length==0 || !output.AsSpan(0,length).StartsWith("/tracking/eye/LeftRightPitchYaw\0"u8)
            || !output.AsSpan(length-16,16).SequenceEqual(frame.AsSpan(frame.Length-16)) || gaze.Take(output,2002)!=0)
            throw new Exception("Direct gaze forwarding failed");
        BinaryPrimitives.WriteSingleBigEndian(frame.AsSpan(frame.Length-4),float.NaN);
        if(!gaze.Receive(frame,3000) || gaze.Take(output,3001)!=0)
            throw new Exception("Invalid direct gaze forwarded");
    }

    private static void CheckTrackingInput()
    {
        var packet = Encoding.UTF8.GetBytes("/réglage/jawOpen\0");
        var tag = (packet.Length + 3) & ~3;
        Array.Resize(ref packet, tag + 8);
        ",f\0\0"u8.CopyTo(packet.AsSpan(tag));
        BinaryPrimitives.WriteSingleBigEndian(packet.AsSpan(tag + 4), .31f);
        var text = new char[packet.Length];
        if (!BabbleOsc.TryReadFloat(packet, packet.Length, text, out var address, out var value) ||
            !address.SequenceEqual("/réglage/jawOpen") || value != .31f)
            throw new Exception("Tracking OSC float or address did not round-trip");
        if (BabbleOsc.TryReadFloat(packet, packet.Length - 1, text, out _, out _))
            throw new Exception("Truncated tracking value accepted");
        var before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 100_000; i++)
            if (!BabbleOsc.TryReadFloat(packet, packet.Length, text, out _, out _))
                throw new Exception("Tracking stream decode failed");
        if (GC.GetAllocatedBytesForCurrentThread() != before)
            throw new Exception("Tracking float decoder allocated per-message storage");
        BinaryPrimitives.WriteSingleBigEndian(packet.AsSpan(tag + 4), float.NaN);
        if (BabbleOsc.TryReadFloat(packet, packet.Length, text, out _, out _))
            throw new Exception("Nonfinite tracking value accepted");
        var timing = new TrackingTiming();
        foreach (var ms in new long[] { 1, 1, 100, 200, 202 }) timing.Record(ms);
        timing.Record(8202);
        if (timing.Pauses != 2 || timing.Last != 8202 || timing.MaxGapMs != 8000) throw new Exception("Input pause accounting failed");
    }

    public static async Task Run()
    {
        CheckDirectGaze();
        CheckTrackingInput();
        int port;
        using(var probe=new UdpClient(new IPEndPoint(IPAddress.Loopback,0)))port=((IPEndPoint)probe.Client.LocalEndPoint!).Port;
        var adapter=new BabbleOsc(NullLogger<BabbleOsc>.Instance,"127.0.0.1",port,"/vb-test");
        try
        {
            using var sender=new UdpClient();
            var samples=new Dictionary<string,float>{{"jawOpen",.31f},{"leftEyeX",(float)Math.Tan(20*Math.PI/180)},
                {"rightEyeX",(float)Math.Tan(-20*Math.PI/180)},{"leftEyeY",.2f},{"leftEyeLid",.65f},
                {"leftEyeBrowRaise",.7f},{"viewbeyond/leftEyeWide",.4f},{"viewbeyond/rightEyeWide",.2f},{"viewbeyond/eyePupil",.63f}};
            for(int attempt=0;attempt<10;attempt++)
            {
                foreach(var (name,value) in samples)
                {
                    var text=Encoding.UTF8.GetBytes("/vb-test/"+name+"\0");var count=(text.Length+3)/4*4;
                    var bytes=new byte[count+8];text.CopyTo(bytes,0);bytes[count]=(byte)',';bytes[count+1]=(byte)'f';
                    BinaryPrimitives.WriteSingleBigEndian(bytes.AsSpan(count+4),value);
                    if(attempt==0 && name=="jawOpen")
                    {
                        int index=0;var parsed=new VRCFaceTracking.Core.OSC.OscMessage(bytes,bytes.Length,ref index);
                        if(parsed.Address!="/vb-test/jawOpen" || parsed.Value is not float)
                            throw new Exception($"OSC parse mismatch: {parsed.Address}, {parsed.Value?.GetType()}");
                    }
                    await sender.SendAsync(bytes,new IPEndPoint(IPAddress.Loopback,port));
                }
                await Task.Delay(30);
                if(adapter.FaceActive && adapter.EyesActive)break;
            }
            if(!adapter.FaceActive || !adapter.EyesActive)throw new Exception($"Adapter freshness did not update; received {adapter.ReceivedPackets}; {adapter.LastError}");
            if(Math.Abs(UnifiedTracking.Data.Shapes[(int)UnifiedExpressions.JawOpen].Weight-.31f)>.0001)throw new Exception("Jaw mapping failed");
            if(Math.Abs(UnifiedTracking.Data.Eye.Left.Gaze.ToYaw()-20)>.0001)throw new Exception("Gaze coordinate conversion failed");
            if(Math.Abs(UnifiedTracking.Data.Shapes[(int)UnifiedExpressions.BrowInnerUpLeft].Weight-.7f)>.0001)throw new Exception("Independent brow mapping failed");
            if(Math.Abs(UnifiedTracking.Data.Shapes[(int)UnifiedExpressions.EyeWideLeft].Weight-.4f)>.0001 ||
               Math.Abs(UnifiedTracking.Data.Shapes[(int)UnifiedExpressions.EyeWideRight].Weight-.2f)>.0001)
                throw new Exception("Independent widening mapping failed");
            if(Math.Abs(PupilAvatarOutput.Read(0,global::Baballonia.PupilPreviewSource.Now)-.63f)>.0001)throw new Exception("Normalized pupil mapping failed");
            new VRCFaceTracking.Core.Params.Data.UnifiedTrackingMutator(NullLogger<VRCFaceTracking.Core.Params.Data.UnifiedTrackingMutator>.Instance,new VrcftSettingsReader()).Load();
            var shaped=IntegratedVrcftOutputService.MutatePreservingEyeControls();
            if(Math.Abs(shaped.Eye.Left.Gaze.ToYaw()-20)>.0001 || Math.Abs(shaped.Shapes[(int)UnifiedExpressions.BrowInnerUpLeft].Weight-.7f)>.0001 ||
               Math.Abs(shaped.Shapes[(int)UnifiedExpressions.EyeWideLeft].Weight-.4f)>.0001)
                throw new Exception("Imported mutations changed the already-shaped eye controls");
            var packet=new byte[FullFaceOscEncoder.PacketLength];
            var pupil=PupilAvatarOutput.FreshSample(global::Baballonia.PupilPreviewSource.Now);
            FullFaceOscEncoder.Encode(shaped,packet,pupil);
            var p=FullFaceOscEncoder.PayloadOffset;
            if(packet[p+10]!=66 || packet[p+11]!=66 || packet[p+12]!=0 || packet[p+13]!=0 ||
               packet[p+23]!=178 || packet[p+36]!=79)
                throw new Exception("Native pupil dilation, brow or jaw output failed");
            FullFaceOscEncoder.Encode(shaped,packet,.25f);
            if(packet[p+10]!=0 || packet[p+11]!=0 || packet[p+12]!=127 || packet[p+13]!=127)
                throw new Exception("Native pupil constriction failed");
            FullFaceOscEncoder.Encode(shaped,packet,PupilAvatarOutput.FreshSample(global::Baballonia.PupilPreviewSource.Now+1));
            if(packet.AsSpan(p+10,4).IndexOfAnyExcept((byte)0)>=0)
                throw new Exception("Stale pupil data was sent");
            FullFaceOscEncoder.Encode(shaped,packet,.85f,eyesActive:false,faceActive:true);
            if(packet.AsSpan(p,26).IndexOfAnyExcept((byte)0)>=0 || packet[p+36]!=79)
                throw new Exception("Stale eye feed affected native eye or jaw output");
            FullFaceOscEncoder.Encode(shaped,packet,.85f,eyesActive:true,faceActive:false);
            if(packet.AsSpan(p+26,76).IndexOfAnyExcept((byte)0)>=0 || packet[p+9]==0 || packet[p+10]!=178)
                throw new Exception("Stale mouth feed affected native mouth or eye output");
            Console.WriteLine("ADAPTER_TEST_OK: loopback-only face/gaze/brow/pupil OSC mapping and native packet encoding.");
        }
        finally { adapter.Teardown(); }
    }
}
