import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

import 'api.dart';

class ResourcesScreen extends StatefulWidget {
  const ResourcesScreen({super.key});
  @override
  State<ResourcesScreen> createState() => _ResourcesScreenState();
}

class _ResourcesScreenState extends State<ResourcesScreen> {
  Map<String, dynamic> resources = {};
  Map<String, dynamic>? plan;
  String? error;

  @override
  void initState() {
    super.initState();
    loadResources();
  }

  Future<void> loadResources() async {
    try {
      final r = await http.get(Uri.parse('$apiBase/resources'));
      setState(() {
        resources = jsonDecode(r.body) as Map<String, dynamic>;
        error = null;
      });
    } catch (e) {
      setState(() => error = 'Cannot reach backend: $e');
    }
  }

  Future<void> optimize() async {
    try {
      final r = await http.post(Uri.parse('$apiBase/optimize'));
      setState(() {
        plan = jsonDecode(r.body) as Map<String, dynamic>;
        error = null;
      });
    } catch (e) {
      setState(() => error = 'Cannot reach backend: $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    final p = plan;
    return Scaffold(
      appBar: AppBar(title: const Text('Resources and allocation')),
      body: ListView(padding: const EdgeInsets.all(12), children: [
        if (error != null) Text(error!, style: const TextStyle(color: Colors.red)),
        Wrap(spacing: 8, runSpacing: 8, children: [
          for (final e in resources.entries)
            Chip(label: Text('${e.key}: ${e.value}')),
        ]),
        const SizedBox(height: 12),
        FilledButton.icon(
          onPressed: optimize,
          icon: const Icon(Icons.auto_awesome),
          label: const Text('Suggest allocation'),
        ),
        if (p != null) ...[
          const SizedBox(height: 12),
          Text(p['label'] as String, style: const TextStyle(fontStyle: FontStyle.italic)),
          const SizedBox(height: 8),
          const Text('Suggested', style: TextStyle(fontWeight: FontWeight.bold)),
          for (final a in p['allocated'] as List)
            ListTile(
              dense: true,
              leading: CircleAvatar(
                  backgroundColor: categoryColor(a['category'] as String), radius: 8),
              title: Text('${a['casualty_id']} (${a['category']}, score ${a['severity_score']})'),
              subtitle: Text((a['resources'] as Map).entries
                  .map((e) => '${e.key} x${e.value}')
                  .join(', ')),
            ),
          const Text('Deferred (missing resources)',
              style: TextStyle(fontWeight: FontWeight.bold)),
          for (final d in p['deferred'] as List)
            ListTile(
                dense: true,
                title: Text('${d['casualty_id']}'),
                subtitle: Text('missing: ${(d['missing'] as List).join(', ')}')),
          const Text('Medic decision required',
              style: TextStyle(fontWeight: FontWeight.bold)),
          for (final id in p['medic_decision_required'] as List)
            ListTile(dense: true, title: Text('$id')),
          Text('Remaining: ${p['remaining']}'),
        ],
      ]),
    );
  }
}