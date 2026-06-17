document.addEventListener('DOMContentLoaded', () => {
    // 1. Theme Toggle Setup
    const body = document.body;
    const themeToggle = document.getElementById('theme-toggle');
    const themeIcon = themeToggle.querySelector('i');
    
    themeToggle.addEventListener('click', () => {
        if (body.classList.contains('dark-theme')) {
            body.classList.remove('dark-theme');
            body.classList.add('light-theme');
            themeIcon.className = 'fa-solid fa-moon';
        } else {
            body.classList.remove('light-theme');
            body.classList.add('dark-theme');
            themeIcon.className = 'fa-solid fa-sun';
        }
    });

    // 2. Tab Navigation Setup
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetTab = btn.getAttribute('data-tab');
            
            // Remove active classes
            tabButtons.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active-view'));
            
            // Add active classes
            btn.classList.add('active');
            const activeContent = document.getElementById(targetTab);
            if (activeContent) {
                activeContent.classList.add('active-view');
            }
        });
    });

    // 3. 3D Tilt Effect Setup (Perspective rotations disabled per user request)
    // 3b. Image Zoom Modal Setup
    const modal = document.getElementById('image-modal');
    const modalImg = document.getElementById('modal-img');
    const captionText = document.getElementById('modal-caption');
    const closeModal = document.querySelector('.close-modal');

    // Attach click listeners to all diagnostic output images in the scanner
    const zoomableImages = document.querySelectorAll('.img-container img');
    zoomableImages.forEach(img => {
        img.style.cursor = 'zoom-in';
        img.addEventListener('click', () => {
            if (img.src && img.src !== window.location.href && img.src !== "") {
                modal.classList.add('active-modal');
                modalImg.src = img.src;
                
                // Get visual card title if present
                const visualCard = img.closest('.visual-card');
                if (visualCard) {
                    const h3 = visualCard.querySelector('h3');
                    if (h3) captionText.textContent = h3.textContent;
                } else {
                    captionText.textContent = "MRI Scan Image Detail View";
                }
            }
        });
    });

    // Close modal handlers
    closeModal.addEventListener('click', () => {
        modal.classList.remove('active-modal');
    });

    modal.addEventListener('click', (e) => {
        if (e.target === modal || e.target === closeModal) {
            modal.classList.remove('active-modal');
        }
    });

    // 4. Sample Browser Variables and Operations
    let selectedSampleImageBlob = null;
    let selectedSampleMaskBlob = null;

    const sampleGrid = document.getElementById('sample-browser-grid');

    // Utility to convert Base64 string to Blob
    function base64ToBlob(base64, mimeType) {
        const byteCharacters = atob(base64);
        const byteNumbers = new Array(byteCharacters.length);
        for (let i = 0; i < byteCharacters.length; i++) {
            byteNumbers[i] = byteCharacters.charCodeAt(i);
        }
        const byteArray = new Uint8Array(byteNumbers);
        return new Blob([byteArray], { type: mimeType });
    }

    // Load sample cases into browser grid
    async function loadSampleCases() {
        try {
            const res = await fetch('/api/samples');
            if (!res.ok) throw new Error('Failed to fetch samples');
            
            const samples = await res.json();
            
            if (samples.length === 0) {
                sampleGrid.innerHTML = '<div class="sample-loading">No sample cases found. Ensure kaggle_3m dataset path is valid.</div>';
                return;
            }
            
            sampleGrid.innerHTML = ''; // Clear loading spinner
            
            samples.forEach(sample => {
                const item = document.createElement('div');
                item.className = 'sample-item';
                item.setAttribute('data-id', sample.id);
                
                const typeClass = sample.has_tumor ? 'tumor' : 'normal';
                const typeLabel = sample.has_tumor ? 'Tumor' : 'Normal';
                
                // Format name for display
                const displayName = sample.name.split(' (')[0];
                
                item.innerHTML = `
                    <span class="sample-name" title="${sample.name}">${displayName}</span>
                    <span class="sample-badge ${typeClass}">${typeLabel}</span>
                `;
                
                item.addEventListener('click', () => selectSampleCase(sample.id, item));
                sampleGrid.appendChild(item);
            });
        } catch (err) {
            console.error('Error loading samples:', err);
            sampleGrid.innerHTML = `<div class="sample-loading text-error"><i class="fa-solid fa-triangle-exclamation"></i> Error loading cases: ${err.message}</div>`;
        }
    }

    // Select a sample case and load its files
    async function selectSampleCase(id, element) {
        // Highlight active grid item
        document.querySelectorAll('.sample-item').forEach(item => item.classList.remove('active-sample'));
        element.classList.add('active-sample');
        
        // Clear custom files inputs and manual selections
        clearFileInputsOnly();
        
        try {
            const res = await fetch(`/api/sample/${id}`);
            if (!res.ok) throw new Error('Failed to fetch sample details');
            
            const data = await res.json();
            
            // Convert Base64 images to Blobs
            selectedSampleImageBlob = base64ToBlob(data.image, 'image/png');
            
            // Update MRI file preview
            const mriContent = document.querySelector('#mri-dropzone .dropzone-content');
            const mriPreview = document.getElementById('mri-preview');
            mriContent.classList.add('hidden');
            mriPreview.style.display = 'flex';
            mriPreview.innerHTML = `<i class="fa-solid fa-file-circle-check"></i> <span>Selected: ${data.name}</span>`;
            
            if (data.has_mask && data.mask) {
                selectedSampleMaskBlob = base64ToBlob(data.mask, 'image/png');
                
                // Update mask preview
                const maskContent = document.querySelector('#mask-dropzone .dropzone-content');
                const maskPreview = document.getElementById('mask-preview');
                maskContent.classList.add('hidden');
                maskPreview.style.display = 'flex';
                maskPreview.innerHTML = `<i class="fa-solid fa-file-circle-check"></i> <span>Selected: Ground Truth Mask</span>`;
            } else {
                selectedSampleMaskBlob = null;
            }
        } catch (err) {
            console.error(err);
            alert('Failed to load sample: ' + err.message);
        }
    }

    // Clear file inputs only (without clearing active sample)
    function clearFileInputsOnly() {
        document.getElementById('mri-file').value = '';
        document.getElementById('mask-file').value = '';
        
        // Restore dropzone prompts
        document.querySelector('#mri-dropzone .dropzone-content').classList.remove('hidden');
        document.getElementById('mri-preview').style.display = 'none';
        document.getElementById('mri-preview').innerHTML = '';
        
        document.querySelector('#mask-dropzone .dropzone-content').classList.remove('hidden');
        document.getElementById('mask-preview').style.display = 'none';
        document.getElementById('mask-preview').innerHTML = '';
    }

    // Clear sample selection when manual files are uploaded or dropped
    function clearSampleSelection() {
        selectedSampleImageBlob = null;
        selectedSampleMaskBlob = null;
        document.querySelectorAll('.sample-item').forEach(item => item.classList.remove('active-sample'));
    }

    // 5. Drag and Drop Setup
    setupDropzone('mri-dropzone', 'mri-file', 'mri-preview');
    setupDropzone('mask-dropzone', 'mask-file', 'mask-preview');

    function setupDropzone(zoneId, inputId, previewId) {
        const dropzone = document.getElementById(zoneId);
        const input = document.getElementById(inputId);
        const preview = document.getElementById(previewId);
        const content = dropzone.querySelector('.dropzone-content');

        ['dragenter', 'dragover'].forEach(eventName => {
            dropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.add('dragover');
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.remove('dragover');
            }, false);
        });

        dropzone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length) {
                input.files = files;
                updatePreview(files[0], content, preview);
                clearSampleSelection(); // Clear selected clinical samples
            }
        }, false);

        input.addEventListener('change', (e) => {
            if (input.files.length) {
                updatePreview(input.files[0], content, preview);
                clearSampleSelection(); // Clear selected clinical samples
            }
        });
    }

    function updatePreview(file, contentEl, previewEl) {
        contentEl.classList.add('hidden');
        previewEl.style.display = 'flex';
        previewEl.innerHTML = `<i class="fa-solid fa-file-circle-check"></i> <span>Selected: ${file.name}</span>`;
    }

    // Initialize sample cases on load
    loadSampleCases();

    // 6. Form Submission & Diagnostics Hub
    const uploadForm = document.getElementById('upload-form');
    const analyzeBtn = document.getElementById('analyze-btn');
    const btnText = analyzeBtn.querySelector('.btn-text');
    const btnLoader = analyzeBtn.querySelector('.btn-loader');
    
    const emptyResults = document.getElementById('empty-results');
    const resultsDashboard = document.getElementById('results-dashboard');

    uploadForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Prepare Form Data
        const formData = new FormData();
        const mriInput = document.getElementById('mri-file');
        const maskInput = document.getElementById('mask-file');
        
        // Check if sample or manual file is selected
        if (selectedSampleImageBlob) {
            formData.append('image', selectedSampleImageBlob, 'mri_scan.png');
            if (selectedSampleMaskBlob) {
                formData.append('mask', selectedSampleMaskBlob, 'mri_mask.png');
            }
        } else if (mriInput.files.length > 0) {
            formData.append('image', mriInput.files[0]);
            if (maskInput.files.length > 0) {
                formData.append('mask', maskInput.files[0]);
            }
        } else {
            alert('Please select a sample MRI scan or upload a custom slice first.');
            return;
        }

        // Set UI loading states
        analyzeBtn.disabled = true;
        btnText.classList.add('hidden');
        btnLoader.classList.remove('hidden');

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.error || 'Server error occurred during scan analysis');
            }

            const data = await response.json();

            // Populate Scanner Dashboard metrics
            document.getElementById('res-prediction').textContent = data.prediction;
            
            // Classification probability
            const probPercent = (data.probability * 100).toFixed(1) + '%';
            document.getElementById('res-probability').textContent = 'Probability: ' + probPercent;
            
            const probBar = document.getElementById('res-prob-bar');
            probBar.style.width = probPercent;
            
            // Adjust card styling depending on prediction
            const predictionCard = document.getElementById('card-prediction');
            if (data.prediction.includes('Positive')) {
                predictionCard.style.borderLeft = '4px solid var(--error)';
                probBar.style.backgroundColor = 'var(--error)';
            } else {
                predictionCard.style.borderLeft = '4px solid var(--success)';
                probBar.style.backgroundColor = 'var(--success)';
            }

            // Dice metrics overlay score
            const diceEl = document.getElementById('res-dice-val');
            const diceCard = document.getElementById('card-dice');
            if (data.dice_score !== null) {
                const dicePct = (data.dice_score * 100).toFixed(2) + '%';
                diceEl.textContent = dicePct;
                diceCard.style.borderLeft = '4px solid var(--success)';
            } else {
                diceEl.textContent = 'N/A';
                diceCard.style.borderLeft = 'none';
            }

            // Populate Tumor Area
            document.getElementById('res-tumor-area').textContent = `${data.tumor_area.cm2} cm²`;
            document.getElementById('res-tumor-pixels').textContent = `${data.tumor_area.pixels.toLocaleString()} positive pixels (${data.tumor_area.mm2} mm²)`;
            
            const areaCard = document.getElementById('card-tumor-area');
            if (data.tumor_area.pixels > 0) {
                areaCard.style.borderLeft = '4px solid var(--accent-xai)';
            } else {
                areaCard.style.borderLeft = 'none';
            }

            // Populate Images
            document.getElementById('img-original').src = 'data:image/png;base64,' + data.original;
            document.getElementById('img-overlay').src = 'data:image/png;base64,' + data.overlay;
            document.getElementById('img-cutout').src = 'data:image/png;base64,' + data.cutout;
            document.getElementById('img-xai').src = 'data:image/png;base64,' + data.xai;

            // Populate Case Variables in Tab 3 (Oncology Report)
            const reportPred = document.getElementById('report-var-pred');
            reportPred.textContent = data.prediction;
            if (data.prediction.includes('Positive')) {
                reportPred.className = 'var-val badge status-error';
            } else {
                reportPred.className = 'var-val badge status-active';
            }

            document.getElementById('report-var-area').textContent = `${data.tumor_area.cm2} cm²`;
            document.getElementById('report-var-prob').textContent = probPercent;
            document.getElementById('report-var-dice').textContent = data.dice_score !== null ? (data.dice_score * 100).toFixed(2) + '%' : 'N/A';
            document.getElementById('report-var-xai').textContent = data.tumor_area.pixels > 0 ? 'ROI Isolated' : 'Normal / Locked';

            // Reset DeepSeek narrative panel since new prediction run was performed
            const reportEmpty = document.getElementById('report-empty-prompt');
            const reportDisplay = document.getElementById('report-narrative-display');
            reportEmpty.classList.remove('hidden');
            reportDisplay.classList.add('hidden');
            reportDisplay.innerHTML = '';
            
            // Disable PDF download until report narrative is generated again
            const pdfBtn = document.getElementById('btn-download-pdf');
            pdfBtn.classList.add('disabled-btn');

            // Show results
            emptyResults.classList.add('hidden');
            resultsDashboard.classList.remove('hidden');
            
            // Smoothly scroll to results dashboard
            resultsDashboard.scrollIntoView({ behavior: 'smooth', block: 'start' });

        } catch (error) {
            console.error(error);
            alert('Analysis Error: ' + error.message);
        } finally {
            // Restore UI states
            analyzeBtn.disabled = false;
            btnText.classList.remove('hidden');
            btnLoader.classList.add('hidden');
        }
    });

    // 7. Clinical Report compiler
    const compileReportBtn = document.getElementById('btn-compile-report');
    const compileBtnText = compileReportBtn.querySelector('.btn-text');
    const compileBtnLoader = compileReportBtn.querySelector('.btn-loader');
    
    const reportEmpty = document.getElementById('report-empty-prompt');
    const reportDisplay = document.getElementById('report-narrative-display');
    const pdfBtn = document.getElementById('btn-download-pdf');

    compileReportBtn.addEventListener('click', async () => {
        // Set loading states
        compileReportBtn.disabled = true;
        compileBtnText.classList.add('hidden');
        compileBtnLoader.classList.remove('hidden');

        try {
            const res = await fetch('/api/generate_report_text');
            if (!res.ok) {
                const errData = await res.json();
                throw new Error(errData.error || 'Server error occurred during report narrative generation');
            }

            const data = await res.json();

            // Formatter: Convert double asterisks to bold tag and line breaks to HTML breaks
            let formattedReport = data.report;
            // First convert bold markers
            formattedReport = formattedReport.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
            // Then replace newlines with breaks
            formattedReport = formattedReport.replace(/\n/g, '<br/>');

            // Render narrative report
            reportDisplay.innerHTML = formattedReport;
            
            // Show report content, hide empty prompt
            reportEmpty.classList.add('hidden');
            reportDisplay.classList.remove('hidden');

            // Enable PDF download button
            pdfBtn.classList.remove('disabled-btn');

        } catch (error) {
            console.error(error);
            alert('Report Generation Error: ' + error.message);
        } finally {
            compileReportBtn.disabled = false;
            compileBtnText.classList.remove('hidden');
            compileBtnLoader.classList.add('hidden');
        }
    });
});
