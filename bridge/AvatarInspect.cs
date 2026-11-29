using System.Text.Json;
using Baballonia.Services.IntegratedVrcft;

internal static class AvatarInspect
{
    public static async Task Run()
    {
        using var source=new ActiveAvatarSource();
        using var cancellation=new CancellationTokenSource(TimeSpan.FromSeconds(15));
        while(!cancellation.IsCancellationRequested)
        {
            try
            {
                var avatar=await source.ReadAsync(cancellation.Token);
                if(avatar!=null)
                {
                    Console.WriteLine(JsonSerializer.Serialize(new {
                        read_only=true,avatar_found=true,eye_sync=avatar.EyeSyncValues,
                        eye_parameters=avatar.Parameters.Select(p=>p.Address).Where(p=>p.Contains("EyeLid")||p.Contains("EyeSquint")||p.EndsWith("EyeSync")).ToArray()
                    }));
                    return;
                }
                await Task.Delay(300,cancellation.Token);
            }
            catch(OperationCanceledException){break;}
        }
        Console.WriteLine("{\"read_only\":true,\"avatar_found\":false}");
    }
}
