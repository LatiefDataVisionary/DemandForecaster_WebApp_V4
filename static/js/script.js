/**
 * ==============================================================================
 * script.js - Otak Frontend (V4.2: Fixed & Synced)
 * ==============================================================================
 */

document.addEventListener('DOMContentLoaded', () => {

    // --- [1] CONFIG & CONSTANTS ---
    const CONFIG = {
        API_ENDPOINT: '/predict',
        LOCALE: 'en-US',          // Format mata uang Amerika (untuk $)
        ANIMATION_DURATION: 1500  // 1.5 detik
    };

    // --- [2] DOM ELEMENT CACHING ---
    const ui = {
        form: document.getElementById('prediction-form'),
        submitBtn: document.getElementById('submit-btn'),
        submitBtnText: document.querySelector('#submit-btn .span-text') || document.querySelector('#submit-btn'), // Fallback selector
        
        // Containers
        instruction: document.getElementById('instruction-message'),
        loader: document.getElementById('loader-wrapper'),
        result: document.getElementById('result-content'), // Perbaiki ID di HTML jika perlu, ini div pembungkus hasil
        resultCard: document.getElementById('result-card'),
        error: document.getElementById('error-message'),
        errorText: document.getElementById('error-text'),

        // Data Display
        valPrediction: document.getElementById('demand-prediction'),
        valRevenue: document.getElementById('revenue-prediction'),
        valRecommendation: document.getElementById('business-recommendation')
    };

    // --- [3] UTILITY FUNCTIONS ---

    /** Format Mata Uang (USD) */
    const formatCurrency = (amount) => {
        return new Intl.NumberFormat(CONFIG.LOCALE, {
            style: 'decimal',
            minimumFractionDigits: 2,
            maximumFractionDigits: 2
        }).format(amount);
    };

    /** Animasi Angka Biasa (Unit) */
    const animateCounter = (element, endValue) => {
        let startTimestamp = null;
        const step = (timestamp) => {
            if (!startTimestamp) startTimestamp = timestamp;
            const progress = Math.min((timestamp - startTimestamp) / CONFIG.ANIMATION_DURATION, 1);
            // Easing: easeOutQuart
            const easeOut = 1 - Math.pow(1 - progress, 4);
            const current = Math.floor(progress * endValue);
            
            element.textContent = new Intl.NumberFormat(CONFIG.LOCALE).format(current);
            
            if (progress < 1) window.requestAnimationFrame(step);
            else element.textContent = new Intl.NumberFormat(CONFIG.LOCALE).format(endValue);
        };
        window.requestAnimationFrame(step);
    };

    /** Animasi Angka Desimal (Revenue) */
    const animateRevenue = (element, endValue) => {
        let startTimestamp = null;
        const step = (timestamp) => {
            if (!startTimestamp) startTimestamp = timestamp;
            const progress = Math.min((timestamp - startTimestamp) / CONFIG.ANIMATION_DURATION, 1);
            
            const easeOut = 1 - Math.pow(1 - progress, 4);
            const current = endValue * easeOut;
            
            element.textContent = formatCurrency(current);
            
            if (progress < 1) window.requestAnimationFrame(step);
            else element.textContent = formatCurrency(endValue);
        };
        window.requestAnimationFrame(step);
    };

    /** Manajemen Tampilan (Loading, Success, Error) */
    const setUIState = (state) => {
        // Sembunyikan semua elemen dinamis
        ui.instruction.classList.add('hidden');
        ui.loader.classList.add('hidden');
        ui.result.classList.add('hidden'); // Container ID: result-content
        ui.error.classList.add('hidden');
        
        // Reset Tombol
        ui.submitBtn.disabled = false;
        // Cek apakah di dalam tombol ada span atau teks langsung
        if (ui.submitBtn.querySelector('.btn-text')) {
             ui.submitBtn.querySelector('.btn-text').textContent = "Analisis & Prediksi Sekarang";
        } else {
             ui.submitBtn.textContent = "Analisis & Prediksi Sekarang";
        }

        switch (state) {
            case 'loading':
                ui.loader.classList.remove('hidden');
                ui.submitBtn.disabled = true;
                 if (ui.submitBtn.querySelector('.btn-text')) {
                    ui.submitBtn.querySelector('.btn-text').textContent = "Memproses AI...";
                } else {
                    ui.submitBtn.textContent = "Memproses AI...";
                }
                break;
            case 'success':
                ui.result.classList.remove('hidden');
                break;
            case 'error':
                ui.error.classList.remove('hidden');
                break;
            default: // initial
                ui.instruction.classList.remove('hidden');
                break;
        }
    };

    // --- [4] MAIN EVENT LISTENER ---

    ui.form.addEventListener('submit', async (e) => {
        e.preventDefault();
        setUIState('loading');
        
        // Ambil data form
        const formData = new FormData(ui.form);
        const payload = {};

        // Parsing pintar tipe data
        for (let [key, value] of formData.entries()) {
            if (key === 'Date' || key.includes("ID") || key === 'Category' || key === 'Region' || key.includes("Condition") || key === 'Seasonality' || key === 'SUPPLIER' || key === 'ITEM TYPE') {
                payload[key] = value;
            } else {
                // Konversi angka (Price, Discount, dll)
                const numVal = parseFloat(value);
                payload[key] = isNaN(numVal) ? 0 : numVal;
            }
        }
        
        console.log("📤 Mengirim Payload:", payload);

        try {
            const response = await fetch(CONFIG.API_ENDPOINT, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();

            if (response.ok) {
                console.log("📥 Sukses Terima Data:", data);

                // --- BAGIAN INI YANG DIPERBAIKI (Sinkronisasi dengan app.py V4.2) ---
                // app.py V4.2 mengirim struktur: { prediction: { value: ... }, business_impact: { revenue_estimation: ... }, analysis: ... }
                // KITA TIDAK LAGI PAKAI 'data.result.*'
                
                let vol, rev, rec;

                if (data.result) {
                    // Jika Anda masih pakai app.py V4.1 (format lama dengan 'result')
                    vol = data.result.prediction.value;
                    rev = data.result.business_impact.revenue_estimation;
                    rec = data.result.analysis.insight_html;
                } else {
                    // Jika pakai app.py V4.2 (Format langsung) - YANG SAYA BERIKAN TERAKHIR
                    vol = data.prediction.value;
                    rev = data.business_impact.revenue_estimation;
                    rec = data.analysis.insight_html;
                }

                // Render ke HTML
                ui.valRecommendation.innerHTML = rec;
                
                // Tampilkan Hasil
                setUIState('success');
                
                // Jalankan Animasi
                animateCounter(ui.valPrediction, vol);
                animateRevenue(ui.valRevenue, rev);

                // Auto Scroll di HP
                if (window.innerWidth <= 1000) {
                    ui.resultCard.scrollIntoView({ behavior: 'smooth' });
                }

            } else {
                throw new Error(data.error || "Gagal memproses prediksi.");
            }

        } catch (err) {
            console.error("🔥 Error:", err);
            ui.errorText.textContent = err.message;
            setUIState('error');
        }
    });

    // Mulai
    setUIState('initial');
});