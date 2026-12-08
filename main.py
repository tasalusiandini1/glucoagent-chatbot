"""Menjalankan skrining seluruh pasien melalui terminal."""
from graph import graf, graf_semua


def jalankan():
    keluaran = graf_semua.invoke({"jalankan_semua": True})
    hasil, ringkasan = keluaran["hasil"], keluaran["ringkasan"]

    print("HASIL SKRINING RISIKO DIABETES - GLUCOAGENT (20 data pertama)\n")
    print(f"{'No':<5}{'Glukosa':>8}{'BMI':>7}{'Usia':>6}{'Prob':>7}  {'Risiko':<10}{'Faktor':>7}  Label Asli")
    for h in hasil[:20]:
        prob = f"{h['probabilitas']:.0%}" if h["probabilitas"] is not None else "-"
        print(f"{h['no']:<5}{h['glukosa']:>8g}{h['bmi']:>7g}{h['usia']:>6g}{prob:>7}  "
              f"{h['tingkat_risiko']:<10}{h['jumlah_faktor']:>7}  {h['label_asli']}")

    print("\nRINGKASAN")
    print(f"{'Total Pasien':<16}: {ringkasan['total_pasien']}")
    for t in ["TINGGI", "SEDANG", "RENDAH", "TINJAUAN"]:
        persen = ringkasan["persen_positif_asli_per_tingkat"].get(t, "-")
        print(f"{t:<16}: {ringkasan[t]:<5} (positif diabetes sebenarnya: {persen})")
    ev = ringkasan["evaluasi_model_data_uji"]
    print(f"\nModel: {ringkasan['model']} | Akurasi {ev['akurasi']:.1%} | F1 {ev['f1']:.3f} "
          f"| ROC-AUC {ev['roc_auc']:.3f} (data uji)")

    print("\nCONTOH LAPORAN SATU PASIEN (data no. 1)\n")
    contoh = {"preg": 6, "plas": 148, "pres": 72, "skin": 35, "insu": 0,
              "mass": 33.6, "pedi": 0.627, "age": 50}
    print(graf.invoke({"data_mentah": contoh})["laporan"])


if __name__ == "__main__":
    jalankan()
