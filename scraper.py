import json
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

import requests
from google import genai
from google.genai import types

# ==========================================
# CONFIGURAÇÕES
# ==========================================
DATA_FILE = "noticias.json"
MAX_NOTICIAS_POR_EXECUCAO = 5   # Evita estourar limite gratuito da API
MAX_HISTORICO = 40              # Mantém as 40 notícias/roteiros mais recentes
MODELO_GEMINI = "gemini-3.5-flash-lite"

# Feeds RSS focados no Palmeiras
RSS_FEEDS = [
    {
        "nome": "Google News (Palmeiras)",
        "url": "https://news.google.com/rss/search?q=Palmeiras&hl=pt-BR&gl=BR&ceid=BR:pt-419",
    },
    {
        "nome": "Nosso Palestra",
        "url": "https://nossopalestra.com.br/feed/",
    },
    {
        "nome": "Gazeta Esportiva (Palmeiras)",
        "url": "https://www.gazetaesportiva.com/times/palmeiras/feed/",
    },
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )
}


def limpar_html(texto: str) -> str:
    if not texto:
        return ""
    texto = re.sub(r"<[^>]+>", " ", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


def normalizar_titulo(titulo: str) -> str:
    titulo = titulo.lower()
    titulo = re.sub(r"[^a-z0-9áéíóúâêîôûãõç\s]", "", titulo)
    palavras = [p for p in titulo.split() if len(p) > 2]
    return " ".join(palavras[:8])


def carregar_historico() -> list:
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def salvar_historico(dados: list) -> None:
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(dados[:MAX_HISTORICO], f, ensure_ascii=False, indent=2)


def buscar_rss() -> list:
    itens = []
    vistos_link = set()
    vistos_titulo = set()

    for feed in RSS_FEEDS:
        try:
            resp = requests.get(feed["url"], headers=HEADERS, timeout=15)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)

            for item in root.findall(".//item")[:10]:
                titulo = limpar_html(item.findtext("title", ""))
                link = (item.findtext("link") or "").strip()
                resumo = limpar_html(item.findtext("description", ""))
                pub_date = (item.findtext("pubDate") or "").strip()

                # Filtra Google News para remover o "- Portal" do título e guardar a fonte real
                fonte = feed["nome"]
                if " - " in titulo and "Google News" in feed["nome"]:
                    partes = titulo.rsplit(" - ", 1)
                    titulo = partes[0].strip()
                    fonte = partes[1].strip()

                if not titulo or not link:
                    continue

                if link in vistos_link:
                    continue

                chave_titulo = normalizar_titulo(titulo)
                if chave_titulo in vistos_titulo:
                    continue

                vistos_link.add(link)
                vistos_titulo.add(chave_titulo)

                itens.append({
                    "titulo_original": titulo,
                    "resumo_original": resumo[:800],
                    "link": link,
                    "fonte": fonte,
                    "pub_date": pub_date,
                    "chave_titulo": chave_titulo,
                })
        except Exception as e:
            print(f"[AVISO] Erro ao ler feed {feed['nome']}: {e}")

    return itens


def gerar_roteiro_gemini(client: genai.Client, noticia: dict) -> dict:
    prompt = f"""
Você é um roteirista sênior de YouTube especializado em notícias do Palmeiras para o canal "Alerta Verde".
Sua tarefa é transformar a notícia abaixo em um roteiro ORIGINAL, autêntico e pronto para narração (voz humana ou voz de IA natural), SEM copiar o texto do portal.

DADOS DA NOTÍCIA:
- Título: {noticia['titulo_original']}
- Fonte: {noticia['fonte']}
- Resumo: {noticia['resumo_original']}

REGRAS OBRIGATÓRIAS:
1. Reescreva 100% com linguagem falada, dinâmica e direta (estilo criador de conteúdo esportivo brasileiro).
2. Inclua marcações explícitas de B-roll / edição entre colchetes, ex: [B-ROLL: Imagens do treino na Academia de Futebol].
3. NÃO invente fatos, valores ou declarações que não estejam no resumo. Se o resumo for curto, foque no contexto conhecido e na análise de impacto para o torcedor.
4. Responda EXCLUSIVAMENTE em JSON válido, seguindo exatamente esta estrutura:
{{
  "categoria": "Mercado | Bastidores | Jogos | Elenco | Lesão",
  "titulos_sugeridos": ["opção 1", "opção 2", "opção 3"],
  "texto_thumbnail": "TEXTO CURTO (2 a 4 palavras)",
  "gancho": "Frase de abertura de 0 a 15 segundos com alto poder de retenção + [B-ROLL: ...]",
  "roteiro_completo": "Roteiro estruturado completo pronto para leitura/locução, dividido em blocos curtos, com todas as marcações [B-ROLL: ...] e [ARTE/CARD: ...] nos momentos certos.",
  "b_roll_lista": ["sugestão de imagem/vídeo 1", "sugestão 2", "sugestão 3"],
  "pergunta_comentarios": "Pergunta direta e polêmica (saudável) para gerar comentários da torcida no final do vídeo.",
  "tempo_estimado": "Ex: 1 min 30s"
}}
"""

    response = client.models.generate_content(
        model=MODELO_GEMINI,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.6,
        ),
    )

    return json.loads(response.text)


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Variável de ambiente GEMINI_API_KEY não encontrada.")

    client = genai.Client(api_key=api_key)
    historico = carregar_historico()

    links_existentes = {n.get("link") for n in historico}
    chaves_existentes = {n.get("chave_titulo") for n in historico}

    candidatas = buscar_rss()
    novas_noticias = [
        n for n in candidatas
        if n["link"] not in links_existentes and n["chave_titulo"] not in chaves_existentes
    ]

    print(f"Encontradas {len(novas_noticias)} notícias novas.")
    processadas = 0

    for noticia in novas_noticias:
        if processadas >= MAX_NOTICIAS_POR_EXECUCAO:
            break

        print(f"Gerando roteiro para: {noticia['titulo_original']}")
        try:
            roteiro = gerar_roteiro_gemini(client, noticia)

            registro = {
                "id": f"av-{int(time.time())}-{processadas}",
                "coletado_em": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "titulo_original": noticia["titulo_original"],
                "fonte": noticia["fonte"],
                "link": noticia["link"],
                "chave_titulo": noticia["chave_titulo"],
                "categoria": roteiro.get("categoria", "Bastidores"),
                "titulos_sugeridos": roteiro.get("titulos_sugeridos", [noticia["titulo_original"]]),
                "texto_thumbnail": roteiro.get("texto_thumbnail", "ALERTA VERDE"),
                "gancho": roteiro.get("gancho", ""),
                "roteiro_completo": roteiro.get("roteiro_completo", ""),
                "b_roll_lista": roteiro.get("b_roll_lista", []),
                "pergunta_comentarios": roteiro.get("pergunta_comentarios", ""),
                "tempo_estimado": roteiro.get("tempo_estimado", "1 min 30s"),
            }

            historico.insert(0, registro)
            processadas += 1
            time.sleep(2)  # Pausa leve para respeitar rate limit gratuito
        except Exception as e:
            print(f"[ERRO] Falha ao processar '{noticia['titulo_original']}': {e}")

    salvar_historico(historico)
    print(f"Finalizado. Total no histórico: {len(historico)}. Novas adicionadas: {processadas}.")


if __name__ == "__main__":
    main()
