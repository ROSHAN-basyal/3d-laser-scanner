import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'screens/camera_screen.dart';
import 'theme/scanner_theme.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const LaserScannerCameraApp());
}

class LaserScannerCameraApp extends StatefulWidget {
  const LaserScannerCameraApp({super.key});

  @override
  State<LaserScannerCameraApp> createState() => _LaserScannerCameraAppState();
}

class _LaserScannerCameraAppState extends State<LaserScannerCameraApp> {
  ThemeMode _themeMode = ThemeMode.dark;

  @override
  void initState() {
    super.initState();
    _syncSystemUi();
  }

  void _setDarkMode(bool enabled) {
    setState(() {
      _themeMode = enabled ? ThemeMode.dark : ThemeMode.light;
    });
    _syncSystemUi();
  }

  void _toggleTheme() {
    _setDarkMode(_themeMode != ThemeMode.dark);
  }

  void _syncSystemUi() {
    final Brightness brightness = _themeMode == ThemeMode.light ? Brightness.light : Brightness.dark;
    SystemChrome.setSystemUIOverlayStyle(scannerSystemUiOverlayStyle(brightness));
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'CiCLOPS Scanner',
      debugShowCheckedModeBanner: false,
      themeMode: _themeMode,
      theme: buildScannerTheme(Brightness.light),
      darkTheme: buildScannerTheme(Brightness.dark),
      home: CameraScreen(
        isDarkMode: _themeMode == ThemeMode.dark,
        onDarkModeChanged: _setDarkMode,
        onToggleTheme: _toggleTheme,
      ),
    );
  }
}
