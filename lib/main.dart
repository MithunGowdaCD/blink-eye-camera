import 'dart:async';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:permission_handler/permission_handler.dart';

List<CameraDescription> _cameras = [];

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    _cameras = await availableCameras();
  } on CameraException catch (e) {
    print('Error initializing cameras: $e');
  }
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Blink Capture',
      theme: ThemeData(primarySwatch: Colors.blue, useMaterial3: true),
      home: const BlinkCapturePage(),
    );
  }
}

class BlinkCapturePage extends StatefulWidget {
  const BlinkCapturePage({super.key});
  @override
  State<BlinkCapturePage> createState() => _BlinkCapturePageState();
}

class _BlinkCapturePageState extends State<BlinkCapturePage> with WidgetsBindingObserver {
  CameraController? _controller;
  Future<void>? _initializeControllerFuture;

  final FaceDetector _faceDetector = FaceDetector(
    options: FaceDetectorOptions(
      enableContours: true,
      performanceMode: FaceDetectorMode.fast,
    ),
  );

  bool _isProcessing = false;
  String _statusText = "Tap 'Start' & Blink 3 Times";
  String? _savedImagePath;
  double _currentEAR = 1.0;
  double _baselineEAR = 0.30;

  // --- Blink Logic Variables ---
  static const int CONSECUTIVE_FRAMES_TO_CONFIRM_BLINK = 2;
  int _consecutiveClosedFrames = 0;
  int _blinkCount = 0;
  Timer? _resetTimer;
  static const int REQUIRED_BLINKS = 3;
  bool _isBlinking = false;
  bool _isCalibrated = false;
  final List<double> _calibrationSamples = [];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initCamera();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _controller?.dispose();
    _faceDetector.close();
    _resetTimer?.cancel();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final cam = _controller;
    if (cam == null || !cam.value.isInitialized) return;
    if (state == AppLifecycleState.inactive) cam.dispose();
    else if (state == AppLifecycleState.resumed) _initCamera();
  }

  Future<void> _initCamera() async {
    if (_cameras.isEmpty) {
      setState(() => _statusText = "No cameras found");
      return;
    }

    try {
      await Permission.camera.request();
      // Request storage permissions for saving to Gallery
      if (Platform.isAndroid) {
        await Permission.storage.request(); // Android 10-12
        await Permission.photos.request();  // Android 13+
      }

      final frontCamera = _cameras.firstWhere(
            (c) => c.lensDirection == CameraLensDirection.front,
        orElse: () => _cameras.first,
      );

      _controller = CameraController(frontCamera, ResolutionPreset.medium, enableAudio: false);
      _initializeControllerFuture = _controller!.initialize();
      await _initializeControllerFuture;

      if (mounted) setState(() => _statusText = "Ready. Tap 'Start Monitor'.");
    } catch (e) {
      print("Camera init error: $e");
      if (mounted) setState(() => _statusText = "Error: $e");
    }
  }

  double _distance(double x1, double y1, double x2, double y2) {
    return sqrt(pow(x2 - x1, 2) + pow(y2 - y1, 2));
  }

  double _calculateEAR(Face face) {
    final leftEye = face.contours[FaceContourType.leftEye]?.points;
    final rightEye = face.contours[FaceContourType.rightEye]?.points;

    if (!_isCalibrated && _calibrationSamples.isEmpty) {
      print('🔍 leftEye: ${leftEye?.length ?? 0}, rightEye: ${rightEye?.length ?? 0}');
    }

    if (leftEye == null || rightEye == null || leftEye.length < 4 || rightEye.length < 4) {
      return 1.0;
    }

    double getX(dynamic p) => p is num ? p.toDouble() : (p.x as num).toDouble();
    double getY(dynamic p) => p is num ? p.toDouble() : (p.y as num).toDouble();

    try {
      // Left Eye
      final lTopY = getY(leftEye[1]);
      final lBottomY = getY(leftEye[2]);
      final lLeftX = getX(leftEye[0]);
      final lRightX = getX(leftEye[3]);
      final vertDistL = (lTopY - lBottomY).abs();
      final horzDistL = (lRightX - lLeftX).abs();

      // Right Eye
      final rTopY = getY(rightEye[1]);
      final rBottomY = getY(rightEye[2]);
      final rLeftX = getX(rightEye[0]);
      final rRightX = getX(rightEye[3]);
      final vertDistR = (rTopY - rBottomY).abs();
      final horzDistR = (rRightX - rLeftX).abs();

      if (horzDistL < 1 || horzDistR < 1) return 1.0;

      final earL = vertDistL / horzDistL;
      final earR = vertDistR / horzDistR;
      return (earL + earR) / 2.0;
    } catch (e) {
      print('❌ EAR error: $e');
      return 1.0;
    }
  }

  void _calibrateThreshold(double ear) {
    if (_isCalibrated) return;
    if (ear > 0.15 && ear < 0.50) {
      _calibrationSamples.add(ear);
      print('📊 Sample ${_calibrationSamples.length}/10: EAR=$ear');
    }
    if (_calibrationSamples.length >= 10) {
      final avg = _calibrationSamples.reduce((a, b) => a + b) / _calibrationSamples.length;
      _baselineEAR = avg * 0.65;
      _isCalibrated = true;
      _calibrationSamples.clear();
      print('🎯 CALIBRATED! Threshold: ${_baselineEAR.toStringAsFixed(3)}');
    }
  }

  Future<void> _checkForBlink() async {
    if (_controller == null || !_controller!.value.isInitialized || _isProcessing) return;
    _isProcessing = true;
    try {
      final image = await _controller!.takePicture();
      final inputImage = InputImage.fromFilePath(image.path);
      final faces = await _faceDetector.processImage(inputImage);
      await File(image.path).delete();

      if (faces.isNotEmpty) {
        final ear = _calculateEAR(faces.first);
        setState(() => _currentEAR = ear);

        if (!_isCalibrated) _calibrateThreshold(ear);

        final threshold = _isCalibrated ? _baselineEAR : 0.25;
        print('EAR: ${ear.toStringAsFixed(3)} | Thresh: ${threshold.toStringAsFixed(3)}');

        if (ear < threshold) {
          _consecutiveClosedFrames++;
          if (_consecutiveClosedFrames >= CONSECUTIVE_FRAMES_TO_CONFIRM_BLINK) {
            _handleBlinkDetected();
            _consecutiveClosedFrames = 0;
          }
        } else {
          _consecutiveClosedFrames = 0;
        }
      }
    } catch (e) {
      print("Error: $e");
    } finally {
      _isProcessing = false;
    }
  }

  void _handleBlinkDetected() {
    _resetTimer?.cancel();
    setState(() {
      _blinkCount++;
      _isBlinking = true;
      _statusText = "Blink $_blinkCount / $REQUIRED_BLINKS ✅";
    });
    print('🎉 BLINK #$_blinkCount!');

    Future.delayed(const Duration(milliseconds: 500), () {
      if (mounted) setState(() => _isBlinking = false);
    });

    if (_blinkCount >= REQUIRED_BLINKS) {
      _stopMonitoring();
      _captureAndSave();
    } else {
      _resetTimer = Timer(const Duration(seconds: 3), () {
        if (mounted) {
          setState(() {
            _blinkCount = 0;
            _statusText = "Reset. Blink 3 Times again.";
          });
        }
      });
    }
  }

  // ✅ UPDATED: Save to Public Gallery (DCIM folder)
  Future<void> _captureAndSave() async {
    if (_controller == null || !_controller!.value.isInitialized) return;
    setState(() => _statusText = "Capturing...");

    try {
      final XFile picture = await _controller!.takePicture();
      final Uint8List imageBytes = await File(picture.path).readAsBytes();

      // ✅ Save to PUBLIC DCIM folder (visible in Gallery app)
      final galleryDir = Directory('/storage/emulated/0/DCIM/BlinkApp');
      if (!await galleryDir.exists()) {
        await galleryDir.create(recursive: true);
      }

      final fileName = 'blink_${DateTime.now().millisecondsSinceEpoch}.jpg';
      final savedFile = await File('${galleryDir.path}/$fileName').writeAsBytes(imageBytes);

      setState(() {
        _savedImagePath = savedFile.path;
        _statusText = "✅ Saved to Gallery!";
      });

      print("📸 Saved to Gallery: ${savedFile.path}");

      Future.delayed(const Duration(seconds: 4), () {
        if (mounted) {
          setState(() {
            _blinkCount = 0;
            _isCalibrated = false;
            _calibrationSamples.clear();
            _statusText = "Ready. Tap 'Start' & Blink 3 Times";
          });
        }
      });

    } catch (e) {
      print("Save error: $e");
      setState(() => _statusText = "Error: $e");
    }
  }

  Timer? _monitorTimer;

  void _startMonitoring() {
    if (_monitorTimer != null) return;
    setState(() {
      _blinkCount = 0;
      _savedImagePath = null;
      _consecutiveClosedFrames = 0;
      _currentEAR = 1.0;
      _isCalibrated = false;
      _calibrationSamples.clear();
      _statusText = "Monitoring... Blink 3 Times!";
    });
    print('🎬 Started');
    _monitorTimer = Timer.periodic(const Duration(milliseconds: 250), (_) => _checkForBlink());
  }

  void _stopMonitoring() {
    _monitorTimer?.cancel();
    _monitorTimer = null;
    _resetTimer?.cancel();
    print('⏹ Stopped');
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("Blink Capture"), backgroundColor: Colors.black),
      body: Column(
        children: [
          Expanded(
            child: Stack(
              children: [
                Container(
                  color: Colors.black,
                  child: _initializeControllerFuture == null
                      ? const Center(child: CircularProgressIndicator())
                      : FutureBuilder<void>(
                    future: _initializeControllerFuture,
                    builder: (context, snapshot) {
                      if (snapshot.connectionState == ConnectionState.done) {
                        return CameraPreview(_controller!);
                      }
                      return const Center(child: CircularProgressIndicator());
                    },
                  ),
                ),
                if (_isBlinking) Container(color: Colors.green.withOpacity(0.3)),
              ],
            ),
          ),
          Container(
            padding: const EdgeInsets.all(16),
            color: Colors.grey[900],
            child: Column(
              children: [
                Container(
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: _blinkCount > 0 ? Colors.blue.withOpacity(0.3) : Colors.transparent,
                    borderRadius: BorderRadius.circular(8),
                    border: Border.all(color: Colors.blue, width: 2),
                  ),
                  child: Column(
                    children: [
                      Text(
                        _statusText,
                        style: TextStyle(
                          color: _blinkCount == 3 ? Colors.green : Colors.white,
                          fontSize: 24,
                          fontWeight: FontWeight.bold,
                        ),
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 8),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: List.generate(3, (index) {
                          return Container(
                            margin: const EdgeInsets.symmetric(horizontal: 4),
                            width: 40,
                            height: 40,
                            decoration: BoxDecoration(
                              color: index < _blinkCount ? Colors.green : Colors.grey[700],
                              shape: BoxShape.circle,
                              border: Border.all(color: Colors.white, width: 2),
                            ),
                            child: Center(
                              child: Text(
                                '${index + 1}',
                                style: const TextStyle(
                                  color: Colors.white,
                                  fontWeight: FontWeight.bold,
                                  fontSize: 18,
                                ),
                              ),
                            ),
                          );
                        }),
                      ),
                      const SizedBox(height: 8),
                      Text(
                        'EAR: ${_currentEAR.toStringAsFixed(3)}',
                        style: TextStyle(
                          color: _currentEAR < (_isCalibrated ? _baselineEAR : 0.25) ? Colors.red : Colors.grey,
                          fontSize: 11,
                        ),
                      ),
                      if (!_isCalibrated)
                        Text(
                          '🎯 Calibrating... (${_calibrationSamples.length}/10)',
                          style: const TextStyle(color: Colors.yellow, fontSize: 10),
                        ),
                    ],
                  ),
                ),
                if (_savedImagePath != null) ...[
                  const SizedBox(height: 8),
                  Text(
                    "📁 Gallery: ${_savedImagePath!.split('/').last}",
                    style: const TextStyle(color: Colors.greenAccent, fontSize: 11),
                  ),
                ],
                const SizedBox(height: 16),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                  children: [
                    ElevatedButton.icon(
                      onPressed: _monitorTimer == null ? _startMonitoring : _stopMonitoring,
                      icon: Icon(_monitorTimer == null ? Icons.play_arrow : Icons.stop),
                      label: Text(_monitorTimer == null ? "Start" : "Stop"),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: _monitorTimer == null ? Colors.blue : Colors.red,
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}