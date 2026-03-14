import 'dart:io';

import 'package:network_info_plus/network_info_plus.dart';

class NetworkUtils {
  static Future<String?> getLikelyDeviceIp() async {
    try {
      final NetworkInfo info = NetworkInfo();
      final String? wifiIp = await info.getWifiIP();
      if (_isValidReachableIpv4(wifiIp)) {
        return wifiIp;
      }
    } catch (_) {
      // Ignore plugin/network errors and fall back to interface scan.
    }

    try {
      final List<NetworkInterface> interfaces = await NetworkInterface.list(
        type: InternetAddressType.IPv4,
        includeLinkLocal: false,
      );
      for (final NetworkInterface iface in interfaces) {
        for (final InternetAddress address in iface.addresses) {
          if (!address.isLoopback && _isPrivateIpv4(address.address)) {
            return address.address;
          }
        }
      }
    } catch (_) {
      return null;
    }
    return null;
  }

  static bool _isValidReachableIpv4(String? value) {
    if (value == null || value.isEmpty) {
      return false;
    }
    if (value == '0.0.0.0' || value == '127.0.0.1') {
      return false;
    }
    return InternetAddress.tryParse(value)?.type == InternetAddressType.IPv4;
  }

  static bool _isPrivateIpv4(String ip) {
    return ip.startsWith('10.') ||
        ip.startsWith('172.') ||
        ip.startsWith('192.168.');
  }
}
