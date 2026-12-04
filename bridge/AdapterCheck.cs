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
    public static async Task Run()
    {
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
