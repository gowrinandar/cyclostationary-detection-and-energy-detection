B5G Spectrum Sensing: OFDM vs. FBMC A Python-based simulation comparing Energy Detection and Cyclostationary Feature Detection for next-generation communication waveforms.

Overview This project evaluates the Probability of Detection (P_d) for two key waveforms across an SNR range of -20 dB to +10 dB: • OFDM: The current 5G standard (utilizing a Cyclic Prefix). • FBMC: A 6G candidate waveform (filter-bank based, no CP).

Detection Methods

Energy Detection (ED): A blind detection method based on average received power.
Cyclostationary Detection (CFD): A feature-based method that exploits signal periodicity (e.g., the Cyclic Prefix in OFDM) to distinguish signal from noise.

Technical Specifications 
• FFT Size: 64 
• Cyclic Prefix (OFDM): 16 samples
• Filter (FBMC): PHYDYAS prototype filter (overlapping factor = 4) 
• Trials: 100 per SNR point
