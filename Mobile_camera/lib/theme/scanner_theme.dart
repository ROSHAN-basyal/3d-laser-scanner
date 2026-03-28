import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

@immutable
class ScannerPalette extends ThemeExtension<ScannerPalette> {
  const ScannerPalette({
    required this.canvas,
    required this.cardSurface,
    required this.elevatedSurface,
    required this.primary,
    required this.secondary,
    required this.onSurface,
    required this.onSurfaceDim,
    required this.border,
    required this.success,
    required this.warning,
    required this.error,
    required this.previewOverlay,
  });

  final Color canvas;
  final Color cardSurface;
  final Color elevatedSurface;
  final Color primary;
  final Color secondary;
  final Color onSurface;
  final Color onSurfaceDim;
  final Color border;
  final Color success;
  final Color warning;
  final Color error;
  final Color previewOverlay;

  static const ScannerPalette dark = ScannerPalette(
    canvas: Color(0xFF08121C),
    cardSurface: Color(0xFF0D1A28),
    elevatedSurface: Color(0xFF132334),
    primary: Color(0xFF59E1C5),
    secondary: Color(0xFF7EDCF6),
    onSurface: Color(0xFFE6F4F1),
    onSurfaceDim: Color(0xFF8CA7AF),
    border: Color(0xFF1F3745),
    success: Color(0xFF3DDC97),
    warning: Color(0xFFE6C15A),
    error: Color(0xFFFF7A90),
    previewOverlay: Color(0xCC041018),
  );

  static const ScannerPalette light = ScannerPalette(
    canvas: Color(0xFFF3FBFC),
    cardSurface: Color(0xFFFFFFFF),
    elevatedSurface: Color(0xFFE7F2F4),
    primary: Color(0xFF0F9D8E),
    secondary: Color(0xFF0EA5C6),
    onSurface: Color(0xFF13232C),
    onSurfaceDim: Color(0xFF5E7681),
    border: Color(0xFFC9DBE0),
    success: Color(0xFF198754),
    warning: Color(0xFFB7791F),
    error: Color(0xFFD6456B),
    previewOverlay: Color(0xB8FFFFFF),
  );

  @override
  ScannerPalette copyWith({
    Color? canvas,
    Color? cardSurface,
    Color? elevatedSurface,
    Color? primary,
    Color? secondary,
    Color? onSurface,
    Color? onSurfaceDim,
    Color? border,
    Color? success,
    Color? warning,
    Color? error,
    Color? previewOverlay,
  }) {
    return ScannerPalette(
      canvas: canvas ?? this.canvas,
      cardSurface: cardSurface ?? this.cardSurface,
      elevatedSurface: elevatedSurface ?? this.elevatedSurface,
      primary: primary ?? this.primary,
      secondary: secondary ?? this.secondary,
      onSurface: onSurface ?? this.onSurface,
      onSurfaceDim: onSurfaceDim ?? this.onSurfaceDim,
      border: border ?? this.border,
      success: success ?? this.success,
      warning: warning ?? this.warning,
      error: error ?? this.error,
      previewOverlay: previewOverlay ?? this.previewOverlay,
    );
  }

  @override
  ThemeExtension<ScannerPalette> lerp(ThemeExtension<ScannerPalette>? other, double t) {
    if (other is! ScannerPalette) {
      return this;
    }
    return ScannerPalette(
      canvas: Color.lerp(canvas, other.canvas, t)!,
      cardSurface: Color.lerp(cardSurface, other.cardSurface, t)!,
      elevatedSurface: Color.lerp(elevatedSurface, other.elevatedSurface, t)!,
      primary: Color.lerp(primary, other.primary, t)!,
      secondary: Color.lerp(secondary, other.secondary, t)!,
      onSurface: Color.lerp(onSurface, other.onSurface, t)!,
      onSurfaceDim: Color.lerp(onSurfaceDim, other.onSurfaceDim, t)!,
      border: Color.lerp(border, other.border, t)!,
      success: Color.lerp(success, other.success, t)!,
      warning: Color.lerp(warning, other.warning, t)!,
      error: Color.lerp(error, other.error, t)!,
      previewOverlay: Color.lerp(previewOverlay, other.previewOverlay, t)!,
    );
  }
}

ThemeData buildScannerTheme(Brightness brightness) {
  final bool isDark = brightness == Brightness.dark;
  final ScannerPalette palette = isDark ? ScannerPalette.dark : ScannerPalette.light;
  final ColorScheme scheme = ColorScheme.fromSeed(
    seedColor: palette.primary,
    brightness: brightness,
    primary: palette.primary,
    secondary: palette.secondary,
    surface: palette.canvas,
    error: palette.error,
  ).copyWith(
    primary: palette.primary,
    secondary: palette.secondary,
    surface: palette.canvas,
    onSurface: palette.onSurface,
    outline: palette.border,
    error: palette.error,
  );

  return ThemeData(
    useMaterial3: true,
    brightness: brightness,
    scaffoldBackgroundColor: palette.canvas,
    colorScheme: scheme,
    fontFamily: 'Roboto',
    extensions: <ThemeExtension<dynamic>>[palette],
    appBarTheme: AppBarTheme(
      backgroundColor: palette.cardSurface,
      foregroundColor: palette.onSurface,
      elevation: 0,
      centerTitle: true,
      titleTextStyle: TextStyle(
        fontFamily: 'Roboto',
        fontSize: 18,
        fontWeight: FontWeight.w700,
        letterSpacing: 0.2,
        color: palette.onSurface,
      ),
    ),
    cardTheme: CardThemeData(
      color: palette.cardSurface,
      elevation: isDark ? 1 : 0,
      shadowColor: Colors.black.withValues(alpha: isDark ? 0.35 : 0.08),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(18),
        side: BorderSide(color: palette.border, width: 0.8),
      ),
      margin: const EdgeInsets.symmetric(vertical: 4),
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: FilledButton.styleFrom(
        backgroundColor: palette.primary,
        foregroundColor: isDark ? const Color(0xFF08121C) : Colors.white,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
        padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
        textStyle: const TextStyle(
          fontWeight: FontWeight.w700,
          fontSize: 13,
          letterSpacing: 0.2,
        ),
      ),
    ),
    elevatedButtonTheme: ElevatedButtonThemeData(
      style: ElevatedButton.styleFrom(
        backgroundColor: palette.elevatedSurface,
        foregroundColor: palette.onSurface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: BorderSide(color: palette.border),
        ),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: palette.elevatedSurface,
      contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: BorderSide(color: palette.border),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: BorderSide(color: palette.border),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: BorderSide(color: palette.primary, width: 1.6),
      ),
      labelStyle: TextStyle(color: palette.onSurfaceDim, fontSize: 13),
      hintStyle: TextStyle(color: palette.onSurfaceDim),
    ),
    switchTheme: SwitchThemeData(
      thumbColor: WidgetStateProperty.resolveWith(
        (Set<WidgetState> states) => states.contains(WidgetState.selected) ? palette.primary : palette.onSurfaceDim,
      ),
      trackColor: WidgetStateProperty.resolveWith(
        (Set<WidgetState> states) => states.contains(WidgetState.selected)
            ? palette.primary.withValues(alpha: 0.32)
            : palette.border,
      ),
    ),
    sliderTheme: SliderThemeData(
      activeTrackColor: palette.primary,
      inactiveTrackColor: palette.border,
      thumbColor: palette.primary,
      overlayColor: palette.primary.withValues(alpha: 0.14),
      trackHeight: 3,
    ),
    dropdownMenuTheme: DropdownMenuThemeData(
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: palette.elevatedSurface,
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: BorderSide(color: palette.border),
        ),
      ),
    ),
    dividerColor: palette.border,
    iconTheme: IconThemeData(color: palette.onSurface),
    textTheme: TextTheme(
      titleMedium: TextStyle(
        color: palette.onSurface,
        fontWeight: FontWeight.w700,
        fontSize: 15,
        letterSpacing: 0.15,
      ),
      bodyMedium: TextStyle(color: palette.onSurface, fontSize: 13),
      bodySmall: TextStyle(color: palette.onSurfaceDim, fontSize: 12),
      labelSmall: TextStyle(
        color: palette.onSurfaceDim,
        fontSize: 10,
        fontWeight: FontWeight.w600,
        letterSpacing: 0.9,
      ),
    ),
  );
}

SystemUiOverlayStyle scannerSystemUiOverlayStyle(Brightness brightness) {
  final bool isDark = brightness == Brightness.dark;
  final ScannerPalette palette = isDark ? ScannerPalette.dark : ScannerPalette.light;
  return SystemUiOverlayStyle(
    statusBarColor: Colors.transparent,
    statusBarIconBrightness: isDark ? Brightness.light : Brightness.dark,
    statusBarBrightness: isDark ? Brightness.dark : Brightness.light,
    systemNavigationBarColor: palette.cardSurface,
    systemNavigationBarIconBrightness: isDark ? Brightness.light : Brightness.dark,
  );
}

extension ScannerThemeLookup on BuildContext {
  ScannerPalette get scannerPalette => Theme.of(this).extension<ScannerPalette>()!;
}
