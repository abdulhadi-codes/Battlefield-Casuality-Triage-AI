import 'package:flutter/material.dart';

const String apiBase = 'http://127.0.0.1:8000';

Color categoryColor(String c) => switch (c) {
      'RED' => Colors.red,
      'YELLOW' => Colors.amber.shade700,
      'GREEN' => Colors.green,
      _ => Colors.black87, // BLACK
    };