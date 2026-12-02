import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

import 'api.dart';

class DetailsScreen extends StatefulWidget {
  final String casualtyId;
  const DetailsScreen({super.key, required this.casualtyId});
  @override
  State<DetailsScreen> createState() => _DetailsScreenState();
}

class _DetailsScreenState extends State<DetailsScreen> {
  Map<String, dynamic>? rec;
  String? error;
  Timer? timer;

  @override
  void initState() {
    super.initState();
    load();
    timer = Timer.periodic(const Duration(seconds: 3), (_) => load());
  }

  @override
  void dispose() {
    timer?.cancel();
    super.dispose();
  }

  Future<void> load() async {
    try {
      final r = await http
          .get(Uri.parse('$apiBase/casualties/${widget.casualtyId}'))
          .timeout(const Duration(seconds: 5));
      if (r.statusCode != 200) throw Exception('HTTP ${r.statusCode}');
      if (!mounted) return;
      setState(() {
        rec = jsonDecode(r.body) as Map<String, dynamic>;
        error = null;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => error = 'Cannot load casualty: $e');
    }
  }

  Widget _section(String title, List<Widget> children) => Card(
        margin: const EdgeInsets.only(bottom: 12),
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text(title, style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 8),
            ...children,
          ]),
        ),
      );

  @override
  Widget build(BuildContext context) {
    final r = rec;
    return Scaffold(
      appBar: AppBar(title: Text('Casualty ${widget.casualtyId}')),
      body: r == null
          ? Center(child: error != null ? Text(error!) : const CircularProgressIndicator())
          : _content(r),
    );
  }

  Widget _content(Map<String, dynamic> r) {
    final a = r['assessment'] as Map<String, dynamic>;
    final ml = a['ml_estimate'] as Map<String, dynamic>;
    final rule = a['rule_assessment'] as Map<String, dynamic>;
    final vit = r['latest_input'] as Map<String, dynamic>;
    final cat = rule['triage_category'] as String;
    final history = (r['history'] as List)
        .map((h) => (h['severity_score'] as num).toDouble())
        .toList();

    return ListView(padding: const EdgeInsets.all(12), children: [
      Card(
        color: categoryColor(cat),
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Text(
            '$cat (prototype category from rules)\n'
            'Model-estimated severity: ${ml['severity_score']}/100   '
            'Rule score: ${rule['rule_severity_score']}',
            style: const TextStyle(color: Colors.white, fontSize: 16),
          ),
        ),
      ),
      if (a['needs_review'] == true)
        Card(
          color: Colors.orange.shade100,
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Text(
                'REVIEW: model and rule scores differ by ${a['score_gap']} points. '
                'Please assess this casualty directly.'),
          ),
        ),
      _section('Latest vitals', [
        Text('HR ${vit['heart_rate']}  |  SpO2 ${vit['spo2']}  |  RR ${vit['respiratory_rate']}'),
        Text('BP ${vit['systolic_bp']}/${vit['diastolic_bp']}  |  Temp ${vit['temperature_c']}'),
        Text('AVPU ${vit['avpu']}  |  Bleeding ${vit['bleeding_indicator']}  |  '
            'Injury ${vit['injury_type']}'),
        Text('Updated ${r['updated_at']}', style: const TextStyle(color: Colors.grey)),
      ]),
      _section('Severity trend (model estimate)', [
        history.length < 2
            ? const Text('Trend appears after 2 or more readings.')
            : SizedBox(
                height: 80,
                width: double.infinity,
                child: CustomPaint(
                    painter: _SparkPainter(history, Theme.of(context).colorScheme.primary))),
      ]),
      _section('Model contributing inputs (SHAP)', [
        for (final f in ml['contributing_factors'] as List)
          Text('${f['feature']} = ${f['value']}   (+${f['contribution_points']} points)'),
      ]),
      _section('Rule-based reason codes (NEWS2)', [
        if ((rule['reason_codes'] as List).isEmpty) const Text('No abnormal components.'),
        for (final c in rule['reason_codes'] as List) Text('${c['note']}  [${c['value']}]'),
      ]),
      Text(a['summary'] as String),
      const SizedBox(height: 8),
      Text(a['disclaimer'] as String,
          style: const TextStyle(fontStyle: FontStyle.italic, color: Colors.grey)),
    ]);
  }
}

class _SparkPainter extends CustomPainter {
  final List<double> v;
  final Color color;
  _SparkPainter(this.v, this.color);

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = color
      ..strokeWidth = 2
      ..style = PaintingStyle.stroke;
    final path = Path();
    for (var i = 0; i < v.length; i++) {
      final x = size.width * i / (v.length - 1);
      final y = size.height - (v[i].clamp(0, 100) / 100) * size.height;
      i == 0 ? path.moveTo(x, y) : path.lineTo(x, y);
    }
    canvas.drawPath(path, paint);
  }

  @override
  bool shouldRepaint(covariant _SparkPainter old) => true;
}