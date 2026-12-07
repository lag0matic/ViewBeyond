using System.Buffers.Binary;
using System.Text;

namespace Baballonia.Services.IntegratedVrcft;

// A complete binocular sample travels in one datagram. The receiver and sender
// run on different threads; keep only the newest valid sample between them.
internal sealed class DirectGaze(string prefix)
{
    private const int AngleBytes = 4 * sizeof(float);
    private readonly byte[] _inputHeader = Header(prefix + "/viewbeyond/directGaze");
    private static readonly byte[] OutputHeader = Header("/tracking/eye/LeftRightPitchYaw");
    private readonly byte[] _angles = new byte[AngleBytes];
    private long? _received;

    private static byte[] Header(string path)
    {
        var address = Encoding.UTF8.GetBytes(path);
        int tag = (address.Length + 4) & ~3;
        var header = new byte[tag + 8];
        address.CopyTo(header, 0);
        ",ffff"u8.CopyTo(header.AsSpan(tag));
        return header;
    }

    public bool Receive(ReadOnlySpan<byte> packet, long now)
    {
        if (packet.Length != _inputHeader.Length + AngleBytes || !packet.StartsWith(_inputHeader)) return false;
        var angles = packet[^AngleBytes..];
        for (int i = 0; i < AngleBytes; i += sizeof(float))
            if (!float.IsFinite(BinaryPrimitives.ReadSingleBigEndian(angles[i..]))) return true;
        lock (_angles)
        {
            angles.CopyTo(_angles);
            _received = now;
        }
        return true;
    }

    public int Take(Span<byte> destination, long now)
    {
        lock (_angles)
        {
            if (_received is not long timestamp) return 0;
            _received = null;
            if (now - timestamp > 250) return 0;
            OutputHeader.CopyTo(destination);
            _angles.CopyTo(destination[OutputHeader.Length..]);
            return OutputHeader.Length + AngleBytes;
        }
    }

    public void Clear() { lock (_angles) _received = null; }
}
