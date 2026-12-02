import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

import 'api.dart';
import 'details_screen.dart';
import 'resources_screen.dart';

void main() => runApp(const TriageApp());

class TriageApp extends StatelessWidget {
  const TriageApp({super.key});
    @override
  Widget build(BuildContext context) => MaterialApp(
        debugShowCheckedModeBanner: false,
        title: 'Casualty Triage (prototype)',
        theme: ThemeData(colorSchemeSeed: Colors.blueGrey, useMaterial3: true),
        home: const QueueScreen(),
      );
}

class QueueScreen extends StatefulWidget {
  const QueueScreen({super.key});
  @override
  State<QueueScreen> createState() => _QueueScreenState();
}

class _QueueScreenState extends State<QueueScreen> {
  List<dynamic> queue = [];
  String label = '';
  String? error;
  bool loading = true;
  Timer? timer;

  @override
  void initState() {
    super.initState();
    fetchQueue();
    timer = Timer.periodic(const Duration(seconds: 3), (_) => fetchQueue());
  }

  @override
  void dispose() {
    timer?.cancel();
    super.dispose();
  }

  Future<void> fetchQueue() async {
    try {
      final r = await http
          .get(Uri.parse('$apiBase/triage/queue'))
          .timeout(const Duration(seconds: 5));
      if (r.statusCode != 200) throw Exception('HTTP ${r.statusCode}');
      final data = jsonDecode(r.body) as Map<String, dynamic>;
      if (!mounted) return;
      setState(() {
        queue = data['queue'] as List<dynamic>;
        label = data['label'] as String? ?? '';
        error = null;
        loading = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        error = 'Cannot reach backend: $e';
        loading = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Treatment Queue'),
        actions: [
          IconButton(
            icon: const Icon(Icons.inventory_2_outlined),
            tooltip: 'Resources',
            onPressed: () => Navigator.push(
              context,
              MaterialPageRoute(builder: (_) => const ResourcesScreen()),
            ),
          ),
        ],
      ),
      body: Column(children: [
        Container(
          width: double.infinity,
          color: Colors.blueGrey.shade50,
          padding: const EdgeInsets.all(10),
          child: Text(
            '${label.isEmpty ? "AI-assisted priority suggestion" : label}\n'
            'Academic prototype, not a medical device.',
            textAlign: TextAlign.center,
          ),
        ),
        if (error != null)
          Container(
            width: double.infinity,
            color: Colors.red.shade50,
            padding: const EdgeInsets.all(8),
            child: Text(error!, style: const TextStyle(color: Colors.red)),
          ),
        Expanded(child: _body()),
      ]),
    );
  }

  Widget _body() {
    if (loading) return const Center(child: CircularProgressIndicator());
    if (queue.isEmpty) {
      return const Center(
          child: Text('No casualties yet. Send some vitals to the API.'));
    }
    return ListView.separated(
      itemCount: queue.length,
      separatorBuilder: (_, __) => const Divider(height: 1),
      itemBuilder: (_, i) {
        final c = queue[i] as Map<String, dynamic>;
        final cat = c['triage_category'] as String;
        return ListTile(
          leading: CircleAvatar(
            backgroundColor: categoryColor(cat),
            child: Text('${i + 1}', style: const TextStyle(color: Colors.white)),
          ),
          title: Text('${c['casualty_id']}  |  $cat'),
          subtitle: Text(
              'Score ${c['severity_score']}  |  SpO2 ${c['spo2']}  |  HR ${c['heart_rate']}'),
          trailing: c['needs_review'] == true
              ? const Chip(label: Text('REVIEW'))
              : null,
          onTap: () => Navigator.push(
            context,
            MaterialPageRoute(
              builder: (_) => DetailsScreen(casualtyId: c['casualty_id'] as String),
            ),
          ),
        );
      },
    );
  }
}