using Newtonsoft.Json;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using VrcftSettings = VRCFaceTracking.Core.Contracts.Services.ILocalSettingsService;
using VrcftSavedSetting = VRCFaceTracking.Core.Contracts.Services.SavedSettingAttribute;

namespace Baballonia.Services.IntegratedVrcft;

/// <summary>
/// Read-only view of the user's existing VRCFaceTracking settings. Keeping this separate from
/// Baballonia's settings means the experiment can use established calibration data without
/// rewriting or corrupting the standalone application's configuration.
/// </summary>
internal sealed class VrcftSettingsReader : VrcftSettings
{
    private readonly Dictionary<string, string> _settings;

    public VrcftSettingsReader()
    {
        var settingsPath = Utils.IsPortable
            ? Path.Combine(Utils.PortableDataDirectory, "VRCFaceTracking", "LocalSettings.json")
            : Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
            "VRCFaceTracking", "VRCFaceTracking", "ApplicationData", "LocalSettings.json");

        try
        {
            _settings = File.Exists(settingsPath)
                ? JsonConvert.DeserializeObject<Dictionary<string, string>>(File.ReadAllText(settingsPath)) ?? []
                : [];
        }
        catch
        {
            _settings = [];
        }
    }

    public Task<T> ReadSettingAsync<T>(string key, T? defaultValue = default, bool forceLocal = false)
    {
        if (!_settings.TryGetValue(key, out var json))
            return Task.FromResult(defaultValue!);

        try
        {
            return Task.FromResult(JsonConvert.DeserializeObject<T>(json) ?? defaultValue!);
        }
        catch
        {
            return Task.FromResult(defaultValue!);
        }
    }

    // This bridge never writes into VRCFT's own configuration. Its settings remain the standalone
    // application's property, making it safe to switch back and forth while testing.
    public Task SaveSettingAsync<T>(string key, T value, bool forceLocal = false) => Task.CompletedTask;

    public async Task Load(object target)
    {
        foreach (var property in target.GetType().GetProperties())
        {
            var attribute = property.GetCustomAttributes(typeof(VrcftSavedSetting), false)
                .OfType<VrcftSavedSetting>()
                .FirstOrDefault();
            if (attribute is null)
                continue;

            var read = typeof(VrcftSettingsReader).GetMethod(nameof(ReadSettingAsync))!
                .MakeGenericMethod(property.PropertyType);
            var task = (Task)read.Invoke(this, [attribute.GetName(), attribute.Default(), attribute.ForceLocal()])!;
            await task.ConfigureAwait(false);
            var value = task.GetType().GetProperty("Result")!.GetValue(task);
            property.SetValue(target, value);
        }
    }

    public Task Save(object target) => Task.CompletedTask;
}
