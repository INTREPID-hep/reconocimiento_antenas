(function () {
  // -----------------------------------------------------------------------
  // DOM elements
  // -----------------------------------------------------------------------
  var modeButtons  = document.querySelectorAll('.mode-btn[data-mode]');
  var modeLabel    = document.getElementById('modeLabel');
  var videoFeed    = document.getElementById('videoFeed');
  var streamState  = document.getElementById('streamState');

  // Pause / Demo
  var pauseBtn = document.getElementById('pauseBtn');
  var demoBtn  = document.getElementById('demoBtn');

  // Crop box toggle
  var cropBoxToggle = document.getElementById('cropBoxToggle');

  // Spinner
  var spinnerOverlay = document.getElementById('spinnerOverlay');

  // Stats
  var fpsValue        = document.getElementById('fpsValue');
  var inferenceValue  = document.getElementById('inferenceValue');
  var inferenceRow    = document.getElementById('inferenceRow');
  var classifierValue = document.getElementById('classifierValue');
  var classifierRow   = document.getElementById('classifierRow');
  var handsValue      = document.getElementById('handsValue');
  var handsRow        = document.getElementById('handsRow');
  var frameValue      = document.getElementById('frameValue');
  var errorBox        = document.getElementById('errorBox');

  // Landmarks-specific
  var gestureSection = document.getElementById('gestureSection');
  var gestureList    = document.getElementById('gestureList');

  // Detection-specific
  var modelSection        = document.getElementById('modelSection');
  var modelSelect         = document.getElementById('modelSelect');
  var detectionHero       = document.getElementById('detectionHero');
  var confirmedLabel      = document.getElementById('confirmedLabel');
  var handDetectionSection = document.getElementById('handDetectionSection');
  var handList            = document.getElementById('handList');
  var windowSection       = document.getElementById('windowSection');
  var windowHistory       = document.getElementById('windowHistory');

  // Crop debug
  var cropPanel = document.getElementById('cropPanel');
  var cropFeed  = document.getElementById('cropFeed');

  // Demo overlay
  var demoOverlay    = document.getElementById('demoOverlay');
  var demoFeed       = document.getElementById('demoFeed');
  var demoLabel      = document.getElementById('demoLabel');
  var demoCategoryImg = document.getElementById('demoCategoryImg');
  var demoExitBtn    = document.getElementById('demoExitBtn');
  var demoRight      = document.getElementById('demoRight');

  // Flag: use header image instead of text titles in demo right panel
  var useHeaderImage = demoRight && demoRight.getAttribute('data-use-header-image') === 'true';
  if (demoRight) {
    var headerImgWrap = demoRight.querySelector('.demo-right-header-img-wrap');
    var textTitles    = demoRight.querySelectorAll('.demo-right-title');
    var textSubtitle  = demoRight.querySelector('.demo-right-subtitle');
    if (headerImgWrap) headerImgWrap.style.display = useHeaderImage ? '' : 'none';
    textTitles.forEach(function (el) { el.style.display = useHeaderImage ? 'none' : ''; });
    if (textSubtitle) textSubtitle.style.display = useHeaderImage ? 'none' : '';
  }

  // -----------------------------------------------------------------------
  // State
  // -----------------------------------------------------------------------
  var currentMode = 'landmarks';
  modeButtons.forEach(function (btn) {
    if (btn.classList.contains('active')) {
      currentMode = btn.getAttribute('data-mode');
    }
  });

  var isPaused       = false;
  var isModelLoading = false;
  var isDemoMode     = false;

  // Category colours (detection)
  var COLORS = {
    A: '#00c800', B: '#c8c800', C: '#c86400', D: '#c800c8', E: '#808080',
  };
  function colorFor(label) { return COLORS[label] || '#ffffff'; }

  // -----------------------------------------------------------------------
  // UI visibility per mode
  // -----------------------------------------------------------------------
  function applyModeUI(mode) {
    currentMode = mode;
    modeLabel.textContent = mode;

    modeButtons.forEach(function (btn) {
      btn.classList.toggle('active', btn.getAttribute('data-mode') === mode);
    });

    // raw: hide everything hand/detection-related
    var showHands     = (mode === 'landmarks' || mode === 'detection');
    var showGestures  = (mode === 'landmarks');
    var showDetection = (mode === 'detection');

    inferenceRow.style.display          = showHands     ? '' : 'none';
    handsRow.style.display              = showHands     ? '' : 'none';
    gestureSection.style.display        = showGestures  ? '' : 'none';

    modelSection.style.display          = showDetection ? '' : 'none';
    detectionHero.style.display         = showDetection ? '' : 'none';
    classifierRow.style.display         = showDetection ? '' : 'none';
    handDetectionSection.style.display  = showDetection ? '' : 'none';
    windowSection.style.display         = showDetection ? '' : 'none';

    // Crop debug stream
    cropPanel.style.display = showDetection ? '' : 'none';
    if (!isPaused) {
      cropFeed.src = showDetection ? '/crop_feed' : '';
    }
  }

  // -----------------------------------------------------------------------
  // Spinner (model loading)
  // -----------------------------------------------------------------------
  function showSpinner(show) {
    isModelLoading = show;
    spinnerOverlay.style.display = show ? 'flex' : 'none';
    modelSelect.disabled = show;
  }

  // -----------------------------------------------------------------------
  // Pause
  // -----------------------------------------------------------------------
  function applyPauseUI(paused) {
    isPaused = paused;
    pauseBtn.textContent = paused ? '▶ Resume' : '⏸ Pause';
    pauseBtn.classList.toggle('active', paused);

    if (paused) {
      streamState.textContent = 'Paused';
    } else {
      // Restart streams by re-setting src
      videoFeed.src = '/video_feed';
      if (currentMode === 'detection') {
        cropFeed.src = '/crop_feed';
      }
      if (isDemoMode) {
        demoFeed.src = '/video_feed_clean';
      }
      streamState.textContent = 'Stream active';
    }
  }

  pauseBtn.addEventListener('click', function () {
    var newPaused = !isPaused;
    fetch('/api/pause', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paused: newPaused }),
    })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (data.ok) {
          applyPauseUI(data.paused);
        }
      })
      .catch(function (err) {
        errorBox.textContent = 'Pause error: ' + String(err);
      });
  });

  // -----------------------------------------------------------------------
  // Crop box toggle
  // -----------------------------------------------------------------------
  cropBoxToggle.addEventListener('change', function () {
    var enabled = cropBoxToggle.checked;
    fetch('/api/crop_box', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: enabled }),
    })
      .then(function (r) { return r.json(); })
      .catch(function (err) {
        errorBox.textContent = 'Crop box error: ' + String(err);
      });
  });

  // -----------------------------------------------------------------------
  // Demo mode (fullscreen)
  // -----------------------------------------------------------------------
  function enterDemo() {
    isDemoMode = true;
    demoOverlay.style.display = 'flex';
    demoFeed.src = '/video_feed_clean';
    // Stop the streams hidden behind the overlay: the server does not encode them if nobody asks for them
    videoFeed.src = '';
    cropFeed.src = '';
    demoLabel.textContent = '';
    document.body.style.overflow = 'hidden';

    // Request browser fullscreen
    var el = document.documentElement;
    if (el.requestFullscreen) {
      el.requestFullscreen().catch(function () {});
    } else if (el.webkitRequestFullscreen) {
      el.webkitRequestFullscreen();
    }
  }

  function exitDemo() {
    isDemoMode = false;
    demoOverlay.style.display = 'none';
    demoFeed.src = '';
    if (!isPaused) {
      videoFeed.src = '/video_feed';
      if (currentMode === 'detection') {
        cropFeed.src = '/crop_feed';
      }
    }
    demoCategoryImg.style.display = 'none';
    demoCategoryImg.src = '';
    document.body.style.overflow = '';

    // Exit browser fullscreen if active
    if (document.fullscreenElement || document.webkitFullscreenElement) {
      if (document.exitFullscreen) {
        document.exitFullscreen().catch(function () {});
      } else if (document.webkitExitFullscreen) {
        document.webkitExitFullscreen();
      }
    }
  }

  demoBtn.addEventListener('click', function () {
    enterDemo();
  });

  demoExitBtn.addEventListener('click', function () {
    exitDemo();
  });

  // ESC to exit demo
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && isDemoMode) {
      exitDemo();
    }
  });

  // Also exit demo when browser exits fullscreen (e.g. user pressed ESC
  // which the browser intercepts before our keydown handler)
  document.addEventListener('fullscreenchange', function () {
    if (!document.fullscreenElement && isDemoMode) {
      exitDemo();
    }
  });
  document.addEventListener('webkitfullscreenchange', function () {
    if (!document.webkitFullscreenElement && isDemoMode) {
      exitDemo();
    }
  });

  // -----------------------------------------------------------------------
  // Mode switching
  // -----------------------------------------------------------------------
  modeButtons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var mode = btn.getAttribute('data-mode');
      if (mode === currentMode) return;

      fetch('/api/mode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: mode }),
      })
        .then(function (r) { return r.json(); })
        .then(function (data) {
          if (data.ok) {
            applyModeUI(mode);
          } else {
            errorBox.textContent = 'Mode switch error: ' + (data.error || 'unknown');
          }
        })
        .catch(function (err) {
          errorBox.textContent = 'Mode switch error: ' + String(err);
        });
    });
  });

  // -----------------------------------------------------------------------
  // Model selection (detection mode) — with spinner
  // -----------------------------------------------------------------------
  modelSelect.addEventListener('change', function () {
    var path = modelSelect.value;
    showSpinner(true);
    fetch('/api/models/select', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: path }),
    })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        showSpinner(false);
        if (data.error) {
          errorBox.textContent = 'Model select error: ' + data.error;
        }
      })
      .catch(function (err) {
        showSpinner(false);
        errorBox.textContent = 'Model select error: ' + String(err);
      });
  });

  // -----------------------------------------------------------------------
  // Render helpers
  // -----------------------------------------------------------------------
  function renderGestures(hands) {
    gestureList.innerHTML = '';
    if (!hands || !hands.length) {
      var li = document.createElement('li');
      li.textContent = 'No hands detected.';
      gestureList.appendChild(li);
      return;
    }
    hands.forEach(function (hand, idx) {
      var li = document.createElement('li');
      li.textContent = '#' + (idx + 1) + ' · ' + (hand.label || 'hand') + ' · ' + (hand.gesture || 'unknown');
      gestureList.appendChild(li);
    });
  }

  function renderDetectionHands(perHand) {
    handList.innerHTML = '';
    if (!perHand || !perHand.length) {
      var li = document.createElement('li');
      li.textContent = 'No hands detected.';
      handList.appendChild(li);
      return;
    }
    perHand.forEach(function (h, idx) {
      var li = document.createElement('li');
      var hl = h.label || '?';
      var hc = h.confidence != null ? (h.confidence * 100).toFixed(1) : '?';
      li.textContent = '#' + (idx + 1) + ' → ' + hl + ' (' + hc + '%)';
      li.style.color = colorFor(hl);
      handList.appendChild(li);
    });
  }

  function renderWindowHistory(hist) {
    windowHistory.innerHTML = '';
    if (!hist || !hist.length) {
      windowHistory.textContent = '-';
      return;
    }
    hist.forEach(function (h) {
      var span = document.createElement('span');
      span.className = 'history-chip';
      span.textContent = h;
      span.style.borderColor = colorFor(h);
      span.style.color = colorFor(h);
      windowHistory.appendChild(span);
    });
  }

  function renderErrors(status) {
    var errors = [];
    if (status.camera_error) errors.push('camera: ' + status.camera_error);
    if (status.tracker_error) errors.push('tracker: ' + status.tracker_error);
    errorBox.textContent = errors.length ? errors.join('\n') : 'No errors.';
  }

  // -----------------------------------------------------------------------
  // Status polling (single endpoint)
  // -----------------------------------------------------------------------
  function refreshStatus() {
    fetch('/api/status', { cache: 'no-store' })
      .then(function (r) { return r.json(); })
      .then(function (s) {
        var mode = s.mode || currentMode;

        // Sync UI if mode changed externally
        if (mode !== currentMode) {
          applyModeUI(mode);
        }

        // Sync pause state from server
        if (s.paused != null && s.paused !== isPaused) {
          applyPauseUI(s.paused);
        }

        // Sync model_loading spinner from server
        if (s.model_loading != null && s.model_loading !== isModelLoading) {
          showSpinner(s.model_loading);
        }

        // Sync crop box toggle from server
        if (s.draw_crop_box != null && cropBoxToggle.checked !== s.draw_crop_box) {
          cropBoxToggle.checked = s.draw_crop_box;
        }

        // Common stats
        fpsValue.textContent   = s.fps != null ? s.fps : '-';
        frameValue.textContent = s.frame_id != null ? s.frame_id : '-';

        if (mode === 'raw') {
          // nothing extra
        } else if (mode === 'landmarks') {
          inferenceValue.textContent = s.inference_ms != null ? s.inference_ms + ' ms' : '-';
          handsValue.textContent     = s.num_hands != null ? s.num_hands : '-';
          renderGestures(s.hands || []);
        } else if (mode === 'detection') {
          inferenceValue.textContent  = s.inference_ms != null ? s.inference_ms + ' ms' : '-';
          classifierValue.textContent = s.batch_inference_ms != null ? s.batch_inference_ms + ' ms' : '-';
          handsValue.textContent      = s.num_hands != null ? s.num_hands : '-';

          // Show buffer fill progress
          var bufInfo = '';
          if (s.crops_buffered != null && s.batch_size != null) {
            bufInfo = ' (' + s.crops_buffered + '/' + s.batch_size + ')';
          }
          classifierValue.textContent += bufInfo;

          var lbl = s.confirmed_label || 'E';
          var disp = lbl !== 'E' ? lbl : '---';
          confirmedLabel.textContent = disp;
          confirmedLabel.style.color = colorFor(lbl);

          renderDetectionHands(s.per_hand || []);
          renderWindowHistory(s.window_history || []);
        }

        // Demo overlay label + category reference image
        if (isDemoMode) {
          var dLbl = s.confirmed_label || 'E';
          if (dLbl !== 'E') {
            demoCategoryImg.src = '/static/images/' + dLbl + '.jpeg';
            demoCategoryImg.style.display = 'block';
          } else {
            demoCategoryImg.style.display = 'none';
          }
        }

        renderErrors(s);
      })
      .catch(function (err) {
        errorBox.textContent = 'Could not read /api/status\n' + String(err);
      });
  }

  // -----------------------------------------------------------------------
  // Stream status
  // -----------------------------------------------------------------------
  videoFeed.addEventListener('load', function () {
    if (!isPaused) {
      streamState.textContent = 'Stream active';
    }
  });
  videoFeed.addEventListener('error', function () {
    streamState.textContent = 'Stream error';
  });

  // -----------------------------------------------------------------------
  // Init
  // -----------------------------------------------------------------------
  applyModeUI(currentMode);
  refreshStatus();
  window.setInterval(refreshStatus, 800);
})();
