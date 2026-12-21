# 1import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =============================================================================
# 0. 출력 폴더 설정
# =============================================================================
OUT_DIR = Path("outputs_mdm2")
OUT_DIR.mkdir(exist_ok=True)

# =============================================================================
# 1. 서열(FASTA) 파일 자동 생성
# =============================================================================
FASTA_CONTENT = """>MDM2_Target_UniProt_Q00987_26-109 (84 aa, Baseline Reference)
TLVRPKPLLLKLLKSVGAQKDTYTMKEVLFYLGQYIMTKRLYDEKQQHIVYCSNDLLGDLFGVPSFSVKEHRKIYTMIYRNLVV

>MDM2_Target_ChainB_seqB (85 aa, from ProteinMPNN jitup metrics.csv)
ETLVRPKPLLLKLLKSVGAQKDTYTMKEVLFYLGQYIMTKRLYDEKQQHIVYCSNDLLGDLFGVPSFSVKEHRKIYTMIYRNLVV

>Round1_lzte3_1_ChainA (76 aa, single sequence)
AIAALDALLSTLMQHEDNCSLAAIDAISNQLAKIKIFSNFLNLIAASVPMTAQAATNVANDLAQFTGLTPTQVANL

>Round2_jitup_1_idx1_ChainA (76 aa, nll_loss: 0.9137, overall_confidence: 0.4010)
KTAEDVLKKGQEAYAEKKYEEAIEYVKKAIELDPNNYLAYFQLAKAYLKLGKKEEAEKYLEKAAELFKEIMESLLP

>Round3_jitup_idx0_ChainA (76 aa, nll_loss: 0.8979597751894316, overall_confidence: 0.4074)
MTAEDYLDKGNEAYAAKKYEEAIEYYKKAIALDPNNYLAYFNLARAYRKLGKDEEADKYLEKAAELFKEIAEALFP
"""
(OUT_DIR / "candidates.fasta").write_text(FASTA_CONTENT.strip() + "\n", encoding="utf-8")

# =============================================================================
# 2. PyMOL 분석 스크립트(analyze_interface.pml) 자동 생성
# =============================================================================
PYMOL_SCRIPT = """# 1. 구조 불러오기 (실제 파일명에 맞게 수정)
fetch 1YCR, async=0
load af3_mdm2_p53.cif, af3_model

# 2. 구조 중첩 (RMSD 측정)
align af3_model, 1YCR

# 3. 기본 시각화 설정
hide everything
show cartoon, 1YCR or af3_model
color orange, 1YCR and chain A
color green, 1YCR and chain B
color slate, af3_model

# 4. 4.5 Å 이내 결합 계면 잔기 추출 (Interface)
select iface_A, (1YCR and chain A) within 4.5 of (1YCR and chain B)
select iface_B, (1YCR and chain B) within 4.5 of (1YCR and chain A)
show sticks, iface_A or iface_B

# 5. 극성 접촉 / 수소결합 후보 거리 표시 (2.0-3.4 Å)
distance h_bonds, iface_A, iface_B, 3.4, mode=2
set dash_color, yellow, h_bonds
set dash_width, 2.5, h_bonds

# 6. 화면 정리 및 줌
zoom iface_A or iface_B, 5
"""
(OUT_DIR / "analyze_interface.pml").write_text(PYMOL_SCRIPT.strip() + "\n", encoding="utf-8")

# =============================================================================
# 3. Stage 1 잠정 Go/No-Go 선별 기준 설정
# =============================================================================
TARGET_LEN_UNIPROT = 84   # UniProt Q00987 (26-109 aa)
TARGET_LEN_DESIGN = 85    # ProteinMPNN jitup metrics.csv 기준
BINDER_LEN = 76           # 설계 미니바인더 길이

CRITERIA = {
    "ipTM_min": 0.75,              # 잠정 ipTM 기준
    "binder_pLDDT_min": 85.0,      # 바인더 전체 평균 pLDDT
    "interface_PAE_max": 8.0,      # 교차 체인 계면 쌍 평균 PAE (Å)
    "max_candidates": 20,          # Stage 2(SPR/BLI) 이월 최대 후보 수
}

METRICS_CSV = "metrics.csv"
AF3_SUMMARY_CSV = "af3_results.csv"

# =============================================================================
# 4. 데이터 로드 & 정합성 점검 & Stage 1 필터링
# =============================================================================
def load_data():
    if Path(METRICS_CSV).exists():
        df_mpnn = pd.read_csv(METRICS_CSV)
        print(f"[INFO] Loaded {METRICS_CSV} ({len(df_mpnn)} rows)")
    else:
        print(f"[INFO] {METRICS_CSV} 없음 -> 제안서 2·3차 실제 데이터로 예시 실행합니다.")
        df_mpnn = pd.DataFrame([
            {
                "sequence_index": 0,
                "nll_loss": 0.8979597751894316,
                "overall_confidence": 0.4074,
                "sequence_recovery": 0.50,
                "sequence_A": "MTAEDYLDKGNEAYAAKKYEEAIEYYKKAIALDPNNYLAYFNLARAYRKLGKDEEADKYLEKAAELFKEIAEALFP",
                "sequence_B": "ETLVRPKPLLLKLLKSVGAQKDTYTMKEVLFYLGQYIMTKRLYDEKQQHIVYCSNDLLGDLFGVPSFSVKEHRKIYTMIYRNLVV",
            },
            {
                "sequence_index": 1,
                "nll_loss": 0.9137938516700000,
                "overall_confidence": 0.4010,
                "sequence_recovery": 0.48,
                "sequence_A": "KTAEDVLKKGQEAYAEKKYEEAIEYVKKAIELDPNNYLAYFQLAKAYLKLGKKEEAEKYLEKAAELFKEIMESLLP",
                "sequence_B": "ETLVRPKPLLLKLLKSVGAQKDTYTMKEVLFYLGQYIMTKRLYDEKQQHIVYCSNDLLGDLFGVPSFSVKEHRKIYTMIYRNLVV",
            },
        ])

    if Path(AF3_SUMMARY_CSV).exists():
        df_af3 = pd.read_csv(AF3_SUMMARY_CSV)
        print(f"[INFO] Loaded {AF3_SUMMARY_CSV} ({len(df_af3)} rows)")
    else:
        # 주의: 제안서 기준 '후보 대응 미확인' 참고용 표시값
        df_af3 = pd.DataFrame([
            {"sequence_index": 0, "ipTM": 0.55, "pTM": 0.70, "binder_pLDDT": 88.2, "interface_PAE": 9.8, "af3_total_len": 161},
            {"sequence_index": 1, "ipTM": 0.38, "pTM": 0.62, "binder_pLDDT": 81.5, "interface_PAE": 13.4, "af3_total_len": 161},
        ])
    return df_mpnn, df_af3

def main():
    df_mpnn, df_af3 = load_data()
    df = pd.merge(df_mpnn, df_af3, on="sequence_index", how="left")

    # 데이터 위생(길이·정합성) 점검
    df["len_A_binder"] = df["sequence_A"].astype(str).str.strip().str.len()
    df["len_B_target"] = df["sequence_B"].astype(str).str.strip().str.len()
    df["expected_total_len"] = df["len_A_binder"] + df["len_B_target"]
    df["len_check"] = np.where(
        (df["len_A_binder"] == BINDER_LEN) &
        (df["len_B_target"].isin([TARGET_LEN_UNIPROT, TARGET_LEN_DESIGN])),
        "PASS", "CHECK_LEN"
    )
    df["af3_match"] = np.where(
        df["expected_total_len"] == df["af3_total_len"],
        "MATCH", "MISMATCH_UNVERIFIED"
    ) if "af3_total_len" in df.columns else "NO_AF3_LEN_DATA"

    # Stage 1 Go/No-Go 필터링
    pass_iptm = df["ipTM"] >= CRITERIA["ipTM_min"]
    pass_plddt = df["binder_pLDDT"] >= CRITERIA["binder_pLDDT_min"]
    pass_pae = df["interface_PAE"] < CRITERIA["interface_PAE_max"]

    df["stage1_status"] = np.where(
        pass_iptm & pass_plddt & pass_pae & (df["af3_match"] == "MATCH"),
        "GO (Pass)", "NO-GO (Hold/Redesign)"
    )

    df = df.sort_values(
        by=["stage1_status", "ipTM", "nll_loss"],
        ascending=[True, False, True]
    ).reset_index(drop=True)
    df["rank"] = df.index + 1

    # CSV 저장
    all_out = OUT_DIR / "mdm2_all_candidates_evaluated.csv"
    df.to_csv(all_out, index=False, encoding="utf-8-sig")

    passed = df[df["stage1_status"] == "GO (Pass)"].head(CRITERIA["max_candidates"])
    pass_out = OUT_DIR / "mdm2_stage2_selected_top20.csv"
    passed.to_csv(pass_out, index=False, encoding="utf-8-sig")

    # 콘솔 출력
    print("\n=== MDM2 Mini-Binder Stage 1 Evaluation Summary ===")
    cols = ["rank", "sequence_index", "len_A_binder", "len_B_target", "af3_match",
            "nll_loss", "overall_confidence", "ipTM", "pTM", "binder_pLDDT", "interface_PAE", "stage1_status"]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))

    print(f"\n[RESULT] 총 후보: {len(df)}개 | 기준 충족(GO): {len(passed)}개")
    if len(passed) == 0:
        print("[ACTION] 기준 충족 후보가 0개입니다. 제안서 원칙에 따라 Stage 2 실험을 보류하고 재설계를 권장합니다.")
    elif len(passed) < 10:
        print(f"[ACTION] 기준 충족 후보가 10개 미만({len(passed)}개)이므로 충족 후보만 Stage 2로 이월합니다.")
    else:
        print(f"[ACTION] 상위 {len(passed)}개 후보를 Stage 2(SPR/BLI, FP/TR-FRET) 검증으로 이월합니다.")

    # 그래프 저장
    plt.figure(figsize=(6.5, 4.5))
    colors = ["#2b8a3e" if s == "GO (Pass)" else "#c92a2a" for s in df["stage1_status"]]
    plt.scatter(df["nll_loss"], df["ipTM"], c=colors, s=80, alpha=0.85, edgecolors="k")
    plt.axhline(CRITERIA["ipTM_min"], color="#1c7ed6", linestyle="--", linewidth=1.2, label=f"ipTM >= {CRITERIA['ipTM_min']}")
    for _, row in df.iterrows():
        plt.annotate(f"idx {int(row['sequence_index'])}", (row["nll_loss"], row["ipTM"]),
                     textcoords="offset points", xytext=(6, 4), fontsize=8)
    plt.xlabel("ProteinMPNN nll_loss (lower is better)")
    plt.ylabel("AlphaFold3 ipTM (higher is better)")
    plt.title("MDM2 Mini-Binder: nll_loss vs ipTM (Stage 1 Screening)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage1_screening_plot.png", dpi=150)

    print(f"\n[SAVED] {OUT_DIR}/candidates.fasta")
    print(f"[SAVED] {OUT_DIR}/analyze_interface.pml")
    print(f"[SAVED] {all_out}")
    print(f"[SAVED] {pass_out}")
    print(f"[SAVED] {OUT_DIR}/stage1_screening_plot.png")

if __name__ == "__main__":
    main()
