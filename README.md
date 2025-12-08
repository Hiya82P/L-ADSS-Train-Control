L-ADSS: Loco-Pilot AI Co-Pilot & Decision Support System

Smart India Hackathon 2025

Problem Statement: Maximization of Section Throughput via AI-Powered Precise Train Traffic Control

L-ADSS is a distributed AI + IoT platform intended for enhancing the safety, efficiency, and real-time decision-making of any railway network.
The system integrates computer vision, pilot vigilance monitoring, and AI-driven traffic control in an effort to transition rail operations from reactive monitoring to a proactive, data-driven ecosystem.

System Architecture

L-ADSS follows the three-layer distributed architecture, simulating real-world connected rail:

1. Layer 1 — Train Clients (The Senses)-
Self-propelled locomotive customers with:
YOLOv8 obstacle and hazard detection
Mediapipe for real-time pilot vigilance monitoring
Local telemetry generation of speed, direction and environment

2. Layer 2 — Control Server (The Brain)-
-A Flask + SocketIO server acting as the central Traffic Manager:
Aggregates data streams from all train clients
Predicts congestion and track conflicts
Generates optimal speed advisories and scheduling decisions

3. Layer 3 — Visualization Dashboard (The Interface)-
Real-time monitoring console, which displays:
Current train camera feeds
System health indicators
Visualization of network-wide activity and scheduling

Core Features:

1) Obstacle Detection
YOLOv8-based human, animal, vehicle, and track obstruction detection.

2) Driver Vigilance Monitoring
Eye-tracking and facial analysis via Mediapipe to detect fatigue or drowsiness.

3) Dynamic Speed Advisory
AI-powered recommendations to optimize speed, avoiding congestion and ensuring safe separation between trains.

4) Learning Fleet Aggregates track and environment data from multiple trains enable better system intelligence over time. 

5) Real-time Communication Low-latency bi-directional updates between clients and the control server. 

Tech Stack:- 

Backend: Python, Flask, SocketIO 
AI/ML: YOLOv8, Mediapipe, OpenCV 
Frontend: HTML5, TailwindCSS, JavaScript 
Protocols: WebSockets, JSON-based telemetry 
Development Tools: VS Code, Git, Python virtual environments

<img width="1776" height="979" alt="Screenshot 2025-12-08 153640" src="https://github.com/user-attachments/assets/45323d6f-16ad-46d5-bf7b-eab8a7e1b37c" />
<img width="1772" height="994" alt="Screenshot 2025-12-08 153322" src="https://github.com/user-attachments/assets/9b8e7784-98e9-4f31-975a-75aad87a1df8" />
<img width="1817" height="996" alt="Screenshot 2025-12-07 233118" src="https://github.com/user-attachments/assets/181e366d-dab4-407e-8079-64c886173061" />

Live Demo:  https://hiya82p.github.io/L-ADSS-Train-Control/
