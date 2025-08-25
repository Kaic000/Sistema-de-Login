
import sys
from dataclasses import dataclass
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RESPOSTAS_REGRAS = {
    "oi": ["Olá!", "Oi! Como posso ajudar?", "E aí!"],
    "tchau": ["Até mais!", "Tchau!", "Volte sempre!"],
    "seu nome": ["Sou um bot simples em Python."],
    "como você está": ["Estou funcional! E você?"]
}

CORPUS_FAQ = [
    ("formas de pagamento", "Aceitamos cartão, pix e boleto."),
    ("prazo de entrega", "Entrega entre 3 e 7 dias úteis."),
    ("suporte", "Nosso suporte funciona 24/7 pelo e-mail suporte@exemplo.com."),
    ("troca e devolução", "Trocas em até 7 dias; consulte nossa política."),
]

@dataclass
class MotorSimilaridade:
    perguntas: List[str]
    respostas: List[str]
    vectorizer: TfidfVectorizer

    @classmethod
    def treinar(cls, pares: List[Tuple[str, str]]):
        perguntas = [p for p, _ in pares]
        respostas = [r for _, r in pares]
        vec = TfidfVectorizer(lowercase=True, ngram_range=(1,2))
        X = vec.fit_transform(perguntas)
        m = cls(perguntas, respostas, vec)
        m._X = X
        return m

    def responder(self, texto: str, limiar=0.3):
        q = self.vectorizer.transform([texto])
        sim = cosine_similarity(q, self._X)[0]
        idx = sim.argmax()
        if sim[idx] >= limiar:
            return self.respostas[idx]
        return None

def responder(texto: str, motor: MotorSimilaridade):
    t = texto.lower()
    for chave, respostas in RESPOSTAS_REGRAS.items():
        if chave in t:
            return respostas[0]
    resp = motor.responder(texto)
    return resp or "Desculpe, não entendi. Pode reformular?"

def loop():
    motor = MotorSimilaridade.treinar(CORPUS_FAQ)
    print("Digite 'sair' para encerrar.")
    while True:
        msg = input("Você: ").strip()
        if msg.lower() == "sair":
            print("Bot: Até logo!")
            break
        print("Bot:", responder(msg, motor))

if __name__ == "__main__":
    if "testar" in sys.argv:
        m = MotorSimilaridade.treinar(CORPUS_FAQ)
        assert m.responder("Qual o prazo de entrega?") is not None
        print("Testes rápidos OK.")
    else:
        loop()
