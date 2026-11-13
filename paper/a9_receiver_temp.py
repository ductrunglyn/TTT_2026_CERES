"""KIỂM TRA 4b (phản biện Ý 4): đầu vào `receiver_temperature.csv` của bộ mô phỏng có tạo đường môi trường → kênh vô tuyến
không, và lớn đến đâu.

Nguồn (chỉ đọc): hai tệp nhiệt độ máy thu đúng mã băm khai trong tài liệu bộ dữ liệu (DIB, danh mục đầu vào
`inputs/block_*/receiver_temperature.csv`), và mã nguồn của chương trình mô phỏng đã phát hành (`candidate_native_v5`,
sha256 032b879c…, cùng một tệp cho A và B): `ApplyReceiverTemperatureNoise` nhân mật độ phổ nhiễu máy thu của từng nút
với T/290 ở mỗi bước 5 phút ⇒ sàn nhiễu dịch 10·log10(T/290) dB, SNR = RSSI − sàn nhiễu của nút NHẬN (nút cha).

Đo trên Data_v2: (i) biến thiên theo thời gian / nút; (ii) quan hệ với nhiệt độ không khí của environment_data;
(iii) RSSI − SNR của liên kết lên cha so với 10·log10(T_cha/290); tương quan với PDR; (iv) khác biệt A / B.
Ra analysis_out/a9_receiver_temp.json.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis_out') + '/'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config as C  # noqa: E402

DATA = str(C.DATA_DIR)
# Simulator inputs (receiver temperature series and the released ns-3 program) are NOT part of the public dataset.
# Set CERES_SIM_DIR to the folder that holds V5_REGENERATION_INTEGRATED_20261024_R1/ and V5_THERMAL_NATIVE_20261024_R1/.
SIM = os.environ.get('CERES_SIM_DIR', '')
if not SIM or not os.path.isdir(SIM):
    sys.exit('a9_receiver_temp.py needs the simulator inputs: set CERES_SIM_DIR (see README, section "Paper analyses").')
TEMP = {'A': f'{SIM}/V5_REGENERATION_INTEGRATED_20261024_R1/A_receiver_temperature.csv',
        'B': f'{SIM}/V5_REGENERATION_INTEGRATED_20261024_R1/B_receiver_temperature.csv'}
TEMP_SHA = {'A': '7c33b976a5b72141b414b7e8002fec26072e5ab5872a8254aacb1fc91dbf1d60',      # khai trong DIB
            'B': '06096b09afc46cb2c83f0174f9bf9a91f831c546739443aaa4f9c6fbcecc5f17'}
NATIVE = f'{SIM}/V5_THERMAL_NATIVE_20261024_R1/candidate_native_v5'
NATIVE_SHA = '032b879c00f67e1191637e1be8c3bc904223613d4bf2a698b2e0100333a2cf26'                # khai trong DIB (A và B)
BLOCK = {'A': 'block_2023_2024', 'B': 'block_2025'}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def q(v, ps=(1, 5, 50, 95, 99)):
    return {f'p{p}': float(np.percentile(v, p)) for p in ps}


res = {'native_sha256_ok': sha(NATIVE) == NATIVE_SHA}
for b in 'AB':
    r = {'temperature_sha256_ok': sha(TEMP[b]) == TEMP_SHA[b]}
    tk = pd.read_csv(TEMP[b])                                              # interval_id, node_id (0 = sink), temperature_k
    t0 = int(tk.interval_id.min())
    tc = tk.temperature_k.to_numpy() - 273.15
    r['n_rows'] = int(len(tk))
    r['temp_c'] = dict(mean=float(tc.mean()), std=float(tc.std()), **q(tc))
    # (i) biến thiên: theo thời gian (trung bình qua nút) và lệch cố định theo nút
    piv = tk.pivot(index='interval_id', columns='node_id', values='temperature_k')
    r['temporal_std_k'] = float(piv.mean(1).std())
    r['node_offset_std_k'] = float((piv.sub(piv.mean(1), axis=0)).mean(0).std())
    r['within_step_node_std_k'] = float(piv.std(1).mean())
    day = (piv.index.to_numpy() - t0) // 288
    r['mean_daily_range_k'] = float(piv.mean(1).groupby(day).agg(lambda s: s.max() - s.min()).mean())
    # (ii) so với nhiệt độ không khí của environment_data (cùng nút, cùng bước)
    env = pd.read_csv(f'{DATA}/{BLOCK[b]}/environment_data.csv', usecols=['node_id', 'timestamp', 'air_temperature'])
    ts = np.sort(env.timestamp.unique())
    env['interval_id'] = t0 + np.searchsorted(ts, env.timestamp.to_numpy())
    m = env.merge(tk, on=['interval_id', 'node_id'], how='inner').dropna()
    d = m.temperature_k - 273.15 - m.air_temperature
    r['vs_air_temperature'] = dict(n=int(len(m)), corr=float(np.corrcoef(m.temperature_k, m.air_temperature)[0, 1]),
                                   diff_mean_c=float(d.mean()), diff_std_c=float(d.std()),
                                   max_abs_diff_c=float(d.abs().max()))
    # (iii) RSSI − SNR của liên kết lên cha = sàn nhiễu của nút cha; so với 10·log10(T_cha / 290)
    lk = pd.read_csv(f'{DATA}/{BLOCK[b]}/link_quality.csv',
                     usecols=['interval_id', 'node_id', 'neighbor_id', 'is_current_parent_link', 'rssi_dbm', 'snr_db', 'pdr'])
    lk = lk[(lk.is_current_parent_link == 1)].dropna(subset=['rssi_dbm', 'snr_db'])
    lk = lk.merge(tk.rename(columns={'node_id': 'neighbor_id', 'temperature_k': 't_parent'}), on=['interval_id', 'neighbor_id'])
    noise = (lk.rssi_dbm - lk.snr_db).to_numpy()                           # sàn nhiễu suy ra (dBm, dấu đổi)
    shift = 10 * np.log10(lk.t_parent.to_numpy() / 290.0)
    A = np.vstack([shift, np.ones_like(shift)]).T
    coef, *_ = np.linalg.lstsq(A, noise, rcond=None)
    resid = noise - A @ coef
    r['noise_floor'] = dict(n=int(len(lk)), implied_noise_dbm=dict(mean=float(noise.mean()), std=float(noise.std()), **q(noise)),
                            thermal_shift_db=dict(mean=float(shift.mean()), std=float(shift.std()), **q(shift)),
                            slope=float(coef[0]), intercept_dbm=float(coef[1]),
                            r2=float(1 - resid.var() / noise.var()), resid_std_db=float(resid.std()),
                            rssi_std_db=float(lk.rssi_dbm.std()))
    ok = lk.pdr.notna()
    r['corr_shift_pdr'] = float(np.corrcoef(shift[ok.to_numpy()], lk.pdr[ok])[0, 1])
    r['corr_shift_snr'] = float(np.corrcoef(shift, lk.snr_db)[0, 1])
    r['corr_rssi_snr'] = float(np.corrcoef(lk.rssi_dbm, lk.snr_db)[0, 1])
    res[b] = r
    print(b, json.dumps({k: v for k, v in r.items() if k not in ('noise_floor',)}, indent=None)[:900])
    print(b, 'noise_floor', json.dumps(r['noise_floor'])[:900])
# (iv) A so với B
res['A_minus_B'] = dict(temp_c=res['A']['temp_c']['mean'] - res['B']['temp_c']['mean'],
                        thermal_shift_db=res['A']['noise_floor']['thermal_shift_db']['mean']
                        - res['B']['noise_floor']['thermal_shift_db']['mean'],
                        implied_noise_dbm=res['A']['noise_floor']['implied_noise_dbm']['mean']
                        - res['B']['noise_floor']['implied_noise_dbm']['mean'])
print('A−B', res['A_minus_B'], 'native sha ok', res['native_sha256_ok'])
json.dump(res, open(HERE_OUT + 'a9_receiver_temp.json', 'w'), indent=1)
