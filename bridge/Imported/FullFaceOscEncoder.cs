using System;
using System.Buffers.Binary;
using VRCFaceTracking.Core.Params.Data;

namespace Baballonia.Services.IntegratedVrcft;

/// <summary>
/// OSC /tracking/face/v1 blob matching official VRCFT 6432e6a's UnifiedData.CopyTo:
/// 14 eye bytes including four pupil keys, then 88 Unified Expression weights.
/// The pinned fork's expression enum is identical to that upstream revision.
/// Pure managed framing avoids upgrading the native OSC library or other runtime dependencies.
/// </summary>
public static class FullFaceOscEncoder
{
    public const int PayloadLength = 102;
    internal const int FirstMouthCameraKey = 26;
    public const int PayloadOffset = 28;
    public const int PacketLength = 132;

    public static int Encode(UnifiedTrackingData data, Span<byte> packet, float? pupil = null)
        => Encode(data, packet, pupil, eyesActive:true, faceActive:true);

    public static int Encode(UnifiedTrackingData data, Span<byte> packet, float? pupil,
                             bool eyesActive, bool faceActive)
    {
        if (packet.Length < PacketLength) throw new ArgumentException("OSC packet buffer is too small", nameof(packet));
        packet = packet[..PacketLength];
        packet.Clear();
        "/tracking/face/v1"u8.CopyTo(packet);
        ",b"u8.CopyTo(packet[20..]);
        BinaryPrimitives.WriteInt32BigEndian(packet[24..], PayloadLength);
        var bytes = packet.Slice(PayloadOffset, PayloadLength);
        var eye = data.Eye;
        bytes[0] = Quantize(eye.Right.Gaze.x);
        bytes[1] = Quantize(-eye.Right.Gaze.x);
        bytes[2] = Quantize(eye.Right.Gaze.y);
        bytes[3] = Quantize(-eye.Right.Gaze.y);
        bytes[4] = Quantize(-eye.Left.Gaze.x);
        bytes[5] = Quantize(eye.Left.Gaze.x);
        bytes[6] = Quantize(eye.Left.Gaze.y);
        bytes[7] = Quantize(-eye.Left.Gaze.y);
        bytes[8] = Quantize(1 - eye.Right.Openness);
        bytes[9] = Quantize(1 - eye.Left.Openness);
        if (pupil is float size)
        {
            // The tracker sends a shared normalized size. Half scale is the resting blendshape.
            var offset = (size - .5f) * 2;
            bytes[10] = bytes[11] = Quantize(offset);
            bytes[12] = bytes[13] = Quantize(-offset);
        }
        for (var index = 0; index < 88; index++)
            bytes[14 + index] = index < data.Shapes.Length ? Quantize(data.Shapes[index].Weight) : (byte)0;
        // Native keys 0–25 cover gaze, lids, pupils and brows.
        // Mask the outgoing copy so the live adapter's data stays intact.
        if (!eyesActive) bytes[..FirstMouthCameraKey].Clear();
        if (!faceActive) bytes[FirstMouthCameraKey..].Clear();
        return PacketLength;
    }

    private static byte Quantize(float value) => float.IsFinite(value) ? (byte)(Math.Clamp(value, 0, 1) * 255) : (byte)0;
}
