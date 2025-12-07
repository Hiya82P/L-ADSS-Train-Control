// static/script.js
document.addEventListener('DOMContentLoaded', () => {

    const socket = io(); // connects to local flask-socketio server
    const videoFeed = document.getElementById('video-feed');
    const systemStatus = document.getElementById('system-status');
    const alertPanel = document.getElementById('alert-panel');
    const alertContent = document.getElementById('alert-content');
    const speedDisplay = document.getElementById('speed-display');
    const optimalSpeedDisplay = document.getElementById('optimal-speed-display');
    const pilotVideo = document.getElementById('pilot-monitor-video');
    const edrTableBody = document.getElementById('edr-table-body');
    const refreshLogBtn = document.getElementById('refresh-log-btn');
    const trackHeatmap = document.getElementById('track-heatmap-container');
    const advisorySpeed = document.getElementById('advisory-speed');
    const advisoryReasons = document.getElementById('advisory-reasons');
    const signalDisplay = document.getElementById('signal-display');
    const trainIdSpan = document.getElementById('train-id');

    // ------------------- UTILITY FUNCTIONS -------------------
    function updateClock() {
        document.getElementById('clock').textContent = new Date().toLocaleTimeString();
    }
    setInterval(updateClock, 1000);
    updateClock();

    async function setupWebcam() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 } });
            pilotVideo.srcObject = stream;
            pilotVideo.play();

            const canvas = document.createElement('canvas');
            const ctx = canvas.getContext('2d');
            pilotVideo.addEventListener('loadedmetadata', () => {
                canvas.width = pilotVideo.videoWidth;
                canvas.height = pilotVideo.videoHeight;
                setInterval(() => {
                    if (pilotVideo.readyState >= 2) {
                        ctx.drawImage(pilotVideo, 0, 0, canvas.width, canvas.height);
                        const data = canvas.toDataURL('image/jpeg', 0.6);
                        socket.emit('webcam_frame', data);
                    }
                }, 200); // 5 fps
            });
        } catch (e) {
            console.warn("No webcam available:", e);
        }
    }

    // render track health heatmap (zones)
    function renderHeatmap(zones, totalFrames, currentPos) {
        if (!zones || !totalFrames) return;
        trackHeatmap.innerHTML = '';
        const totalWidth = 100;

        // Render zones
        zones.forEach(z => {
            const end = Math.min(z.end_frame, totalFrames);
            const startPc = (z.start_frame / totalFrames) * totalWidth;
            const endPc = (end / totalFrames) * totalWidth;
            const widthPc = endPc - startPc;
            if (widthPc <= 0) return;
            const seg = document.createElement('div');
            seg.style.position = 'absolute';
            seg.style.left = `${startPc}%`;
            seg.style.width = `${widthPc}%`;
            seg.className = 'h-full';
            if (z.health === 'GOOD') seg.style.background = 'rgba(34,197,94,0.35)';
            else if (z.health === 'WEAK') seg.style.background = 'rgba(250,204,21,0.35)';
            else if (z.health === 'CRITICAL') seg.style.background = 'rgba(239,68,68,0.35)';
            seg.title = z.message;
            trackHeatmap.appendChild(seg);
        });

        // Render current position marker
        const posPc = (currentPos / totalFrames) * totalWidth;
        const marker = document.createElement('div');
        marker.style.position = 'absolute';
        marker.style.left = `${posPc}%`;
        marker.style.width = '2px';
        marker.style.height = '100%';
        marker.style.background = 'white';
        marker.style.zIndex = '10';
        trackHeatmap.appendChild(marker);
    }
    
    // EDR logs
    socket.on('log_data', (arr) => {
        edrTableBody.innerHTML = '';
        if (!arr || arr.length === 0) {
            edrTableBody.innerHTML = `<tr><td colspan="3" class="text-gray-500 p-4">No events recorded</td></tr>`;
            return;
        }
        arr.slice(0, 50).forEach(e => {
            const row = document.createElement('tr');
            row.className = "border-b border-gray-800";
            row.innerHTML = `<td class="p-2 font-mono">${e.timestamp}</td><td class="p-2">${e.type}</td><td class="p-2">${e.detail}</td>`;
            edrTableBody.appendChild(row);
        });
    });

    // ------------------- SOCKET HANDLERS -------------------
    socket.on('connect', () => {
        console.log("Local dashboard connected");
        socket.emit('request_log');
        setupWebcam();
    });
    
    socket.on('connected', (data) => {
        // This is sent on initial connection to get the train ID
        if (data.train_id) {
            trainIdSpan.textContent = data.train_id;
        }
    });

    socket.on('update', data => {
        // Correct syntax for template literals and element properties
        if (data.image) {
            videoFeed.src = `data:image/jpeg;base64,${data.image}`;
        }

        // Update system status
        if (data.system_status) {
            systemStatus.textContent = data.system_status;
            systemStatus.className = 'text-3xl font-extrabold mt-2';
            if (data.system_status === 'INIT') {
                systemStatus.classList.add('text-gray-400');
            } else if (data.system_status === 'ONLINE') {
                systemStatus.classList.add('text-green-400');
            }
        }
        
        // Update alerts and border
        if (data.status) {
            let innerHTML = '';
            let alertClass = '';
            
            if (data.vigilance) { // Vigilance alert takes priority
                innerHTML = `<strong>DRIVER DROWSINESS DETECTED</strong>`;
                alertClass = 'text-red-400 blink';
            } else if (data.status.status === 'SAFE') {
                innerHTML = `✅ ${data.status.message}`;
                alertClass = 'text-green-400';
            } else {
                let blink = data.status.color.includes('blink') ? 'blink' : '';
                let textColor = data.status.color.includes('alert') ? 'text-red-400' : 'text-yellow-400';
                innerHTML = `<div class="${textColor} ${blink}"><strong>${data.status.message}</strong></div>`;
            }
            alertContent.innerHTML = innerHTML;

            const panel = document.getElementById('alert-panel');
            panel.className = `bg-gray-800 p-4 rounded text-center border-2 ${data.status.border || ''}`;
        }
        
        if (typeof data.speed !== 'undefined') {
            speedDisplay.textContent = `${data.speed} km/h`;
        }
        
        optimalSpeedDisplay.textContent = `AI OPTIMAL: ${data.optimal_speed || '--'} km/h`;
        advisorySpeed.textContent = `${data.optimal_speed || '--'} km/h`;
        
        // Update advisory reasons based on data
        let reasons = [];
        if (data.status && data.status.status === 'ALERT') {
            reasons.push("Obstacle on track");
        } else if (data.status && data.status.status === 'ADVISORY') {
            reasons.push("Object near track");
        }
        if (data.vigilance) {
            reasons.push("Pilot drowsiness detected");
        }
        
        advisoryReasons.innerHTML = reasons.length > 0
            ? reasons.map(r => `<li>${r}</li>`).join('')
            : '<li>No advisories</li>';

        if (data.signal !== undefined) {
            signalDisplay.textContent = data.signal;
            signalDisplay.className = 'text-2xl font-mono mt-2';
            if (data.signal === 'CLEAR') {
                signalDisplay.classList.add('text-green-400');
            } else {
                signalDisplay.classList.add('text-red-400');
            }
        }
        
        if (data.track_health_map && data.total_frames) {
            renderHeatmap(data.track_health_map, data.total_frames, data.frame_pos);
        }
    });

    refreshLogBtn.addEventListener('click', () => {
        socket.emit('request_log');
    });

});