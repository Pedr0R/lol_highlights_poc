# LoL Highlights Clipper (PoC) 🚀

Esse projeto é uma prova de conceito (PoC) para automatizar o corte de melhores momentos (highlights) de partidas de League of Legends. 

Ele assiste ao vídeo de gameplay gravado, usa o OpenCV para procurar por imagens de referência (como o feed de abates no canto da tela) e corta automaticamente esses trechos do vídeo usando a biblioteca MoviePy, agrupando jogadas que aconteceram próximas no tempo.

---

## ⚡ Quick Setup

### 1. Instale as dependências
Abra o terminal e instale as bibliotecas necessárias:
```bash
pip install opencv-python numpy moviepy tqdm colorama
```

### 2. Como rodar
Para processar um vídeo, basta rodar o script passando o caminho do vídeo (`-v`) e a imagem do template de busca (`-t`):
```bash
python lol_highlight_clipper.py -v assets/gameplay1.mp4 -t assets/template1.png -o assets_output
```
*Os clipes cortados e um resumo da execução (`summary.json`) serão salvos na pasta definida em `-o` (por padrão, `assets_output`).*

### 3. Rodar testes
Se quiser validar o funcionamento geral da PoC de forma rápida, execute o script de testes:
```bash
python run_tests.py
```
