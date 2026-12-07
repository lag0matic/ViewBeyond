using System.Globalization;

// One writer for each stream. Reporting runs on a separate thread so disk
// access cannot hold up the receive or avatar output loop.
internal sealed class TrackingTiming
{
    private long _last, _pauses, _maxGapMs;
    public long Last => Volatile.Read(ref _last);
    public long Pauses => Volatile.Read(ref _pauses);
    public long MaxGapMs => Volatile.Read(ref _maxGapMs);

    public void Record(long now)
    {
        var previous = _last;
        if (previous == now) return;
        if (previous != 0)
        {
            var gap = now - previous;
            if (gap >= 100) Interlocked.Increment(ref _pauses);
            if (gap > _maxGapMs) Volatile.Write(ref _maxGapMs, gap);
        }
        Volatile.Write(ref _last, now);
    }

    public static async Task WriteLog(string folder, Func<string> snapshot, CancellationToken token)
    {
        var path = Path.Combine(folder, "bridge-timing.log");
        using var timer = new PeriodicTimer(TimeSpan.FromMinutes(1));
        try
        {
            while (await timer.WaitForNextTickAsync(token))
            {
                var info = new FileInfo(path);
                if (info.Exists && info.Length >= 256 * 1024)
                    File.Move(path, path + ".previous", overwrite: true);
                var record = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture)
                    + $" pid={Environment.ProcessId} " + snapshot() + Environment.NewLine;
                await File.AppendAllTextAsync(path, record, token);
            }
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested) { }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine("Bridge timing log unavailable: " + ex.Message);
        }
    }
}
