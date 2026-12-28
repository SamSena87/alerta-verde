import json
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urljoin
import xml.etree.ElementTree as ET

import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

# ==========================================
# CONFIGURAÇÕES
# ==========================================
DATA_FILE = "noticias.json"
MAX_NOTICIAS_POR_EXECUCAO = 5
MAX_HISTORICO = 200
MODELO_GEMINI = "gemini-3.5-flash-lite"

RSS_FEEDS = [
    {
        "nome": "Nosso Palestra",
        "url": "https://nossopalestra.com.br/feed/",
    },
    {
        "nome": "Gazeta Esportiva (Palmeiras)",
        "url": "https://www.gazetaesportiva.com/times/palmeiras/feed/",
    },
    {
        "nome": "Verdazzo",
        "url": "https://www.verdazzo.com.br/feed/",
    },
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "pt-BR,pt;q=0.9",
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


def extrair_conteudo_e_imagens(url: str) -> tuple[str, list]:
    """Extrai o texto principal e as URLs de imagens (og:image + imagens do artigo)."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15, allow_redirects=True)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        imagens = []
        vistos = set()

        def adicionar_img(src: str):
            if not src:
                return
            src = urljoin(resp.url, src.strip())
            if not src.startswith("http"):
                return
            lower = src.lower()
            # Ignora ícones, logos pequenos, pixels de rastreio e SVGs
            bloqueios = ["logo", "icon", "avatar", "banner", "ads", "sprite", ".svg", "pixel", "emoji", "whatsapp"]
            if any(b in lower for b in bloqueios):
                return
            if src not in vistos:
                vistos.add(src)
                imagens.append(src)

        # 1. Imagem principal (og:image / twitter:image)
        for meta_sel in [
            {"property": "og:image"},
            {"name": "twitter:image"},
            {"property": "og:image:secure_url"},
        ]:
            tag = soup.find("meta", attrs=meta_sel)
            if tag and tag.get("content"):
                adicionar_img(tag["content"])

        # Remove elementos que não são conteúdo da notícia
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
            tag.decompose()

        container = soup.find("article") or soup.find("main") or soup

        # 2. Imagens dentro do corpo da matéria
        for img in container.find_all("img"):
            src = img.get("data-src") or img.get("data-lazy-src") or img.get("src")
            adicionar_img(src)
            if len(imagens) >= 5:
                break

        # 3. Parágrafos de texto
        paragrafos = []
        for p in container.find_all("p"):
            texto = p.get_text(" ", strip=True)
            if len(texto) >= 45:
                paragrafos.append(texto)

        conteudo = "\n\n".join(paragrafos)
        return conteudo[:5000], imagens[:5]
    except Exception as e:
        print(f"[AVISO] Não foi possível extrair matéria completa de {url}: {e}")
        return "", []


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
                fonte = feed["nome"]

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


def gerar_roteiro_gemini(client: genai.Client, noticia: dict, texto_completo: str) -> dict:
    prompt = f"""
Você é um roteirista sênior de YouTube especializado em notícias do Palmeiras para o canal "Linha Verde FC".
Sua tarefa é transformar a matéria abaixo em um roteiro ORIGINAL, completo e envolvente de **1 minuto e 30 segundos a 2 minutos** de narração.
O campo "roteiro_completo" DEVE ter **NO MÍNIMO 260 palavras** e no máximo 360 palavras de fala efetiva (sem contar as marcações [B-ROLL: ...] e [ARTE/CARD: ...]).

DADOS DA MATÉRIA:
- Título: {noticia['titulo_original']}
- Fonte: {noticia['fonte']}
- Conteúdo da matéria:
\"\"\"
{texto_completo}
\"\"\"

REGRAS OBRIGATÓRIAS:
1. NÃO copie frases da matéria original: reescreva 100% em linguagem falada, dinâmica e com ritmo de vídeo para YouTube.
2. Aproveite TODOS os detalhes importantes presentes na matéria (nomes, números, contexto, próximos passos).
3. NÃO invente fatos, valores ou declarações que não estejam no texto acima.
4. Inclua marcações de tela entre colchetes ao longo do texto: [B-ROLL: ...] e [ARTE/CARD: ...].
5. Responda EXCLUSIVAMENTE em JSON válido, seguindo exatamente esta estrutura:
{{
  "categoria": "Mercado | Bastidores | Jogos | Elenco | Lesão",
  "titulos_sugeridos": ["opção 1", "opção 2", "opção 3"],
  "texto_thumbnail": "TEXTO CURTO E FORTE (2 a 4 palavras)",
  "gancho": "Abertura forte de 0 a 15 segundos + [B-ROLL: ...]",
  "roteiro_completo": "Roteiro completo de 260 a 360 palavras de locução (dividido em parágrafos curtos), com marcações [B-ROLL: ...] e [ARTE/CARD: ...].",
  "b_roll_lista": ["sugestão de imagem/vídeo 1", "sugestão 2", "sugestão 3", "sugestão 4"],
  "pergunta_comentarios": "Pergunta direta para gerar debate nos comentários.",
  "descricao_youtube": "Descrição otimizada para SEO do YouTube (2 parágrafos curtos com palavras-chave naturais sobre o Palmeiras e o tema da notícia + chamada para se inscrever no Linha Verde FC).",
  "hashtags": ["#Palmeiras", "#Verdao", "#LinhaVerdeFC", "#FutebolBrasileiro", "#NoticiasDoPalmeiras"],
  "tags_seo": "palmeiras, noticias do palmeiras, verdao, linha verde fc, mercado da bola palmeiras",
  "tempo_estimado": "1 min 45s"
}}
"""

    response = client.models.generate_content(
        model=MODELO_GEMINI,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.65,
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

        print(f"Buscando matéria e imagens: {noticia['titulo_original']}")
        texto_completo, imagens_materia = extrair_conteudo_e_imagens(noticia["link"])
        print(f" -> {len(texto_completo)} caracteres e {len(imagens_materia)} imagens extraídas.")

        if len(texto_completo) < 400:
            print(" -> Pulando: pouco conteúdo extraído da matéria.")
            continue

        try:
            roteiro = gerar_roteiro_gemini(client, noticia, texto_completo)

            registro = {
                "id": f"lv-{int(time.time())}-{processadas}",
                "coletado_em": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "titulo_original": noticia["titulo_original"],
                "fonte": noticia["fonte"],
                "link": noticia["link"],
                "chave_titulo": noticia["chave_titulo"],
                "imagens_materia": imagens_materia,
                "categoria": roteiro.get("categoria", "Bastidores"),
                "titulos_sugeridos": roteiro.get("titulos_sugeridos", [noticia["titulo_original"]]),
                "texto_thumbnail": roteiro.get("texto_thumbnail", "LINHA VERDE FC"),
                "gancho": roteiro.get("gancho", ""),
                "roteiro_completo": roteiro.get("roteiro_completo", ""),
                "b_roll_lista": roteiro.get("b_roll_lista", []),
                "pergunta_comentarios": roteiro.get("pergunta_comentarios", ""),
                "descricao_youtube": roteiro.get("descricao_youtube", ""),
                "hashtags": roteiro.get("hashtags", ["#Palmeiras", "#Verdao", "#LinhaVerdeFC"]),
                "tags_seo": roteiro.get("tags_seo", "palmeiras, noticias do palmeiras, verdao, linha verde fc"),
                "tempo_estimado": roteiro.get("tempo_estimado", "1 min 45s"),
            }

            historico.insert(0, registro)
            processadas += 1
            time.sleep(2)
        except Exception as e:
            print(f"[ERRO] Falha ao processar '{noticia['titulo_original']}': {e}")

    salvar_historico(historico)
    print(f"Finalizado. Total no histórico: {len(historico)}. Novas adicionadas: {processadas}.")


if __name__ == "__main__":
    main()
