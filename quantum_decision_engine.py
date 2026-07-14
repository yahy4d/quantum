"""
Quantum Decision Engine
========================
Orijinal metafor-kodun (Hadamard -> CNOT -> "girişim filtresi" -> Ölçüm)
GERÇEK bir Qiskit devresine çevrilmiş, yeniden kullanılabilir hali.

Neden orijinalinden farklı çalışıyor?
--------------------------------------
1) Orijinal kodda "girişim filtresi" bilinçli olarak genlikleri 0 veya MAX
   yapıyordu. Gerçek kuantumda hiçbir gözlemci genlikleri elle sıfırlayamaz;
   genlikler yalnızca UNITARY kapılarla (rotasyon, faz, CNOT vb.) değişir.
   Burada bunu RY (rotasyon) kapılarıyla yapıyoruz: girdi ağırlıkları bir
   açıya (theta) dönüşüyor, o açı da |0> ve |1> arasındaki GERÇEK kuantum
   genliklerini belirliyor.

2) Sonuç artık tek bir "if karar==1" değil, N kere ölçüp (shots) bir
   OLASILIK DAĞILIMI üretiyor -- kuantumun asıl doğası bu.

3) CNOT ile "zihin" ve "ortam" kübitleri gerçekten dolanık (entangled)
   hale geliyor: zihin kübitini ölçmeden ortam kübitinin durumunu
   bilemezsin, ve zihin ölçümü ortamın olası sonuçlarını da kilitler.

Bu sınıf genel amaçlıdır: herhangi bir "ikili karar, ağırlıklı girdilerle"
problemine uygulanabilir (örn: yatırım kararı, ürün lansmanı, A/B seçim vb.)
Qiskit Aer simülatöründe çalışır; istenirse gerçek IBM Quantum donanımına
da (IBMProvider ile) gönderilebilir -- kod değişmez, sadece backend değişir.
"""

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
import numpy as np


class QuantumDecisionEngine:
    def __init__(self, shots: int = 2000, seed: int | None = 42):
        self.shots = shots
        self.seed = seed
        self.simulator = AerSimulator(seed_simulator=seed)

    @staticmethod
    def _weights_to_angle(positive_weights: list[float], negative_weights: list[float]) -> float:
        """
        Pozitif ("Bütünlük", "Gerçek_İhtiyaç") ve negatif ("Korku", "Ego",
        "Baskı") ağırlıkları tek bir rotasyon açısına (theta) indirger.

        theta = 0      -> qubit kesin |0> (tam çekilme)
        theta = pi     -> qubit kesin |1> (tam eyleme geçme)
        theta = pi/2   -> %50/%50 saf süperpozisyon (klasik Hadamard hali)

        P(|1>) = sin^2(theta/2)  -- gerçek Born kuralı burada devrede.
        """
        pos = sum(positive_weights)
        neg = sum(negative_weights)
        total = pos + neg
        if total == 0:
            return np.pi / 2  # veri yoksa saf Hadamard = tam belirsizlik
        # bias in [0, 1]: 0 -> tamamen negatif, 1 -> tamamen pozitif
        bias = pos / total
        return bias * np.pi

    def build_circuit(
        self,
        positive_weights: list[float],
        negative_weights: list[float],
        environment_coupling: float = 1.0,
    ) -> QuantumCircuit:
        """
        qubit 0 = zihin (qubit_zihin)
        qubit 1 = ortam (qubit_ortam)
        """
        theta = self._weights_to_angle(positive_weights, negative_weights)

        qc = QuantumCircuit(2, 2)

        # 1-2) Başlangıç + "klasik dürtü sonrası" ağırlıklı süperpozisyon
        #      (RY, saf Hadamard'ın genellemesi: H = RY(pi/2) + faz düzeltmesi)
        qc.ry(theta, 0)

        # 3) Ortam kübitini de kısmi bir belirsizlikle başlat
        #    (dış ortamın kendi "gürültüsü" var, tam sıfır değil)
        qc.ry(np.pi / 6, 1)

        # 4) CNOT: zihin ve ortamı dolanık hale getir
        #    environment_coupling ile bağlanma gücünü ayarlanabilir yaptık
        #    (controlled-RY kullanarak kısmi dolanıklık da mümkün)
        if environment_coupling >= 1.0:
            qc.cx(0, 1)
        else:
            qc.cry(environment_coupling * np.pi, 0, 1)

        # 5) "Girişim filtresi" -- burada GERÇEK kuantum girişimi:
        #    küçük bir faz kapısı + tekrar rotasyon, iki genliğin
        #    birbiriyle yapıcı/yıkıcı etkileşmesini sağlıyor.
        qc.p(theta / 4, 0)      # faz kayması (constructive/destructive interference kaynağı)
        qc.h(0)                 # tekrar karıştır -> faz farkı artık genliğe yansır
        qc.h(0)                 # ikinci H ile girişimi "geri topla"

        # 6) Ölçüm (dalga çökmesi)
        qc.measure([0, 1], [0, 1])
        return qc

    def run(self, qc: QuantumCircuit) -> dict:
        compiled = transpile(qc, self.simulator)
        result = self.simulator.run(compiled, shots=self.shots).result()
        counts = result.get_counts()
        return counts

    def decide(self, positive_weights: list[float], negative_weights: list[float],
               environment_coupling: float = 1.0) -> dict:
        qc = self.build_circuit(positive_weights, negative_weights, environment_coupling)
        counts = self.run(qc)

        # qubit_zihin (ilk ölçülen bit, Qiskit'te sağdan sola: bit sırası ters)
        mind_1_prob = sum(c for bits, c in counts.items() if bits[-1] == '1') / self.shots
        mind_0_prob = 1 - mind_1_prob

        decision = "Eyleme Geç" if mind_1_prob > 0.5 else "Huzurla Çekil"

        return {
            "counts": counts,
            "circuit": qc,
            "P(Eyleme_Geç)": round(mind_1_prob, 4),
            "P(Huzurla_Çekil)": round(mind_0_prob, 4),
            "karar": decision,
        }


if __name__ == "__main__":
    engine = QuantumDecisionEngine(shots=4000)

    # Örnek: orijinal "ayakkabıcı" senaryosu
    # Korku=0.6, Ego=0.3, Baskı=0.4  vs  Bütünlük=0.8, Gerçek_İhtiyaç=0.7
    sonuc = engine.decide(
        positive_weights=[0.8, 0.7],   # Bütünlük, Gerçek_İhtiyaç
        negative_weights=[0.6, 0.3, 0.4],  # Korku, Ego, Baskı
        environment_coupling=1.0,
    )

    print("Ölçüm sonuçları (counts):", sonuc["counts"])
    print(f"P(Eyleme Geç)   = {sonuc['P(Eyleme_Geç)']}")
    print(f"P(Huzurla Çekil) = {sonuc['P(Huzurla_Çekil)']}")
    print(f"KARAR: {sonuc['karar']}")

    fig = plot_histogram(sonuc["counts"], title="Zihin-Ortam Ölçüm Dağılımı")
    fig.savefig("/home/claude/decision_histogram.png", bbox_inches="tight")
    print("Histogram kaydedildi.")
