from PyInstaller.utils.hooks import collect_delvewheel_libs_directory, copy_metadata

datas, binaries = collect_delvewheel_libs_directory('cv2_enumerate_cameras')
datas += copy_metadata('cv2-enumerate-cameras')
