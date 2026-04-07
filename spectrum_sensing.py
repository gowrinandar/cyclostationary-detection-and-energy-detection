import numpy as np
from scipy import signal
import matplotlib.pyplot as plt

# 1. SIGNAL GENERATION (OFDM & FBMC)

def make_ofdm_signal(n_symbols=10, n_fft=64, cp_size=16, snr_db=10):
    signals = []
    for _ in range(n_symbols):
        data = (np.random.choice([-1, 1], n_fft) + 1j * np.random.choice([-1, 1], n_fft)) / np.sqrt(2)
        time_data = np.fft.ifft(data)
        cp = time_data[-cp_size:]
        symbol = np.concatenate([cp, time_data])
        signals.append(symbol)
    
    s = np.concatenate(signals)
    s = s / np.sqrt(np.mean(np.abs(s)**2)) # Normalize to unit power
    
    noise_pwr = 1 / (10**(snr_db/10))
    noise = np.sqrt(noise_pwr/2) * (np.random.randn(len(s)) + 1j*np.random.randn(len(s)))
    return s + noise

def make_fbmc_signal(n_subcarriers=64, n_syms=10, snr_db=10):
    h_coeffs = [1.0, 0.971960, 0.707107, 0.235147]
    L = 4 * n_subcarriers
    freq_pts = np.zeros(L)
    freq_pts[0] = h_coeffs[0]
    for k in range(1, 4):
        freq_pts[k * n_subcarriers] = h_coeffs[k] / 2
        freq_pts[L - k * n_subcarriers] = h_coeffs[k] / 2
    proto_filter = np.real(np.fft.ifft(freq_pts) * L)

    out = np.zeros(n_subcarriers * n_syms + len(proto_filter), dtype=complex)
    for s_idx in range(n_syms):
        data = np.random.choice([-1, 1], n_subcarriers)
        for k in range(n_subcarriers):
            phase = 1j ** ((k + s_idx) % 4)
            carrier = np.exp(2j * np.pi * k * np.arange(len(proto_filter)) / n_subcarriers)
            offset = s_idx * n_subcarriers
            if offset + len(proto_filter) < len(out):
                out[offset:offset+len(proto_filter)] += phase * data[k] * (proto_filter * carrier)

    out = out / np.sqrt(np.mean(np.abs(out)**2))
    noise_pwr = 1 / (10**(snr_db/10))
    noise = np.sqrt(noise_pwr/2) * (np.random.randn(len(out)) + 1j*np.random.randn(len(out)))
    return out + noise

#DETECTION LOGIC

def energy_detection(sig, thresh):
    avg_pwr = np.mean(np.abs(sig)**2)
    return avg_pwr > thresh, avg_pwr

def cyclo_detection(sig, alpha_list, thresh):
    N = len(sig)
    avg_pwr = np.mean(np.abs(sig)**2)
    best_peak = 0
    
    for a in alpha_list:
        t = np.arange(N)
        shifted = sig * np.exp(-1j * 2 * np.pi * a * t)
        corr = np.abs(np.mean(sig * np.conj(shifted))) / avg_pwr
        if corr > best_peak:
            best_peak = corr
            
    return best_peak > thresh, best_peak

#MAIN SIMULATION

if __name__ == "__main__":
    print("Initializing Final Beyond 5G Comparative Simulation...")

    snr_vals = np.arange(-20, 11, 5) 
    trials = 100 

    pd_energy_ofdm, pd_cyclo_ofdm = [], []
    pd_energy_fbmc, pd_cyclo_fbmc = [], []

    # Alphas tuned for the 64-subcarrier structure
    ofdm_alphas = [1/80, 1/64] 

    for snr in snr_vals:
        e_hits_ofdm = c_hits_ofdm = 0
        e_hits_fbmc = c_hits_fbmc = 0

        noise_pwr = 1 / (10**(snr/10))
        
        # Energy Threshold: 25% margin above the current noise floor
        e_thresh = noise_pwr + 0.25 
        
        c_thresh = 0.005 

        for _ in range(trials):
            # --- OFDM ---
            s_ofdm = make_ofdm_signal(snr_db=snr)
            det_e, _ = energy_detection(s_ofdm, e_thresh)
            det_c, _ = cyclo_detection(s_ofdm, ofdm_alphas, c_thresh)
            if det_e: e_hits_ofdm += 1
            if det_c: c_hits_ofdm += 1

            # --- FBMC ---
            s_fbmc = make_fbmc_signal(snr_db=snr)
            det_e, _ = energy_detection(s_fbmc, e_thresh)
            det_c, _ = cyclo_detection(s_fbmc, ofdm_alphas, c_thresh)
            if det_e: e_hits_fbmc += 1
            if det_c: c_hits_fbmc += 1

        pd_energy_ofdm.append(e_hits_ofdm/trials)
        pd_cyclo_ofdm.append(c_hits_ofdm/trials)
        pd_energy_fbmc.append(e_hits_fbmc/trials)
        pd_cyclo_fbmc.append(c_hits_fbmc/trials)
        print(f"Completed SNR: {snr} dB")

    # --- PLOTTING ---
    plt.figure(figsize=(10, 6))
    
    plt.plot(snr_vals, pd_energy_ofdm, 'o-', label='Energy Detection (OFDM)', color='blue', alpha=0.7)
    plt.plot(snr_vals, pd_energy_fbmc, 'x-', label='Energy Detection (FBMC)', color='red', alpha=0.7)
    
    plt.plot(snr_vals, pd_cyclo_ofdm, 's--', label='Cyclostationary (OFDM)', color='cyan', linewidth=2)
    plt.plot(snr_vals, pd_cyclo_fbmc, 'd--', label='Cyclostationary (FBMC)', color='orange', linewidth=2)
    
    plt.axhline(0.9, color='black', linestyle=':', label='Target Pd=0.9')
    plt.title("Final Performance: ED vs CFD for B5G Waveforms", fontsize=14)
    plt.xlabel("SNR (dB)", fontsize=12)
    plt.ylabel("Probability of Detection (Pd)", fontsize=12)
    plt.ylim([-0.05, 1.1])
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('Spectrum_Sensing_Final.png', dpi=300)
    plt.show()