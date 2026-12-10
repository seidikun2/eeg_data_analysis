# EEG/BCI · análise local por projeto, sujeito, sessão e registro

Python 3.12 recomendado:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m streamlit run app.py
```

No ambiente cloud preparado, use `source /workspace/venvs/eeg_data_analysis/bin/activate`.
Se a home não for gravável: `export MPLCONFIGDIR=/workspace/.cache/matplotlib XDG_CACHE_HOME=/workspace/.cache`.
Dados e relatórios permanecem locais. Não versionar gravações ou identificações pessoais.

## Fluxo

1. **Controle dos dados** — informe a raiz, atualize o índice e revise inclusão, bloco, comentário, ciclo, repetição, canais/trials excluídos e fonte de treino.
2. **Verificar qualidade** — confira arquivos, timestamps, marcadores, épocas, baseline e viabilidade da CV por bloco.
3. **Produzir relatório** — selecione protocolos, TGSP/CSP e classificadores. A área avançada reúne janelas, offsets, bancos de bandas, C/gamma, orçamento, baseline e decimação.
4. **Consultar resultados** — abra os HTMLs gravados ou baixe o ZIP completo. Passe a pasta de saída mesmo quando os CSVs originais estiverem em outro volume. Extraia o ZIP e abra `index.html` para preservar os links.

Uma execução bem-sucedida publica um novo catálogo em `<saída>/<timestamp>/`. Os catálogos
anteriores ficam disponíveis. Reexecute o mesmo comando com a mesma pasta de saída para retomar
uma análise interrompida ou atualizar a apresentação após editar comentários. Pré-processamento,
épocas, qualidade, ERP, espectros, ERD, PCA, ajuste do IM e avaliação têm checkpoints locais.
As chaves registradas em `parameters_qc.json` incluem hashes dos arquivos de entrada, dependências
entre etapas, parâmetros efetivos, código e versões das bibliotecas. Comentários ficam na apresentação.
Exclusões de trials invalidam as épocas e análises dependentes. Parâmetros de modelo invalidam
a avaliação correspondente. Os canais utilizáveis do IM definem o modelo e permanecem fixos
para todos os online da mesma calibração. O catálogo só fica visível após a gravação final. Checkpoints incompletos são ignorados ao retomar.

O terminal mostra o bloco atual, a etapa em andamento e o tempo decorrido. Durante etapas
longas, há uma atualização a cada 30 segundos, inclusive quando a execução aguarda o cache.
Para uma primeira passagem, acrescente `--quick` ao comando. O modo rápido usa um candidato
por combinação e CV de até 3 folds externos e 2 internos. Ele mantém os registros, protocolos
e pipelines selecionados. A configuração efetiva é gravada no relatório. Rode sem `--quick`
para a busca completa.

A opção `--force` ou o controle equivalente em **Produzir relatório** recalcula os checkpoints
da seleção. `--cache-dir` permite escolher outro diretório. O padrão é `<saída>/.checkpoints/`.
Use somente um cache local de confiança. Os checkpoints usam serialização Python para objetos
MNE e estimadores e podem conter sinal pré-processado. Mantenha cache, índices, relatórios e
gravações fora do Git.

A estimativa inicial de duração é **heurística**, baseada no número de registros, candidatos, protocolos e folds. Após cada registro, o tempo restante é recalculado pelo custo médio observado. Duração, canais e carga da máquina alteram a precisão; o primeiro registro pode demorar mais. Modelos não são ajustados no check de qualidade.

## Dados: Brasil e Italia

```text
dados/
  Projeto Brasil/AB01/S1/IM_treino/..._signal_20260101_120000.csv
  Projeto Brasil/AB01/S1/IM_treino/..._signal_20260101_123000.csv
  Projeto Brasil/AB01/S1/online_com_feedback/..._signal_20260101_130000.csv
  Projeto Italia/AB01/S1/EM_treino/..._signal_20260101_110000.csv
```

Para dados organizados por grupo, passe a pasta acima de `CTRL` ou `TEST` em `--root`.
O índice reconhece caminhos como `BCI_Dados/CTRL/AB01/S1/IM_treino/` e
`BCI_Dados/TEST/AB01/S1/IM_treino/`. O preenchimento a partir do caminho vale para grupos
em branco ou `UNASSIGNED`. Metadados com grupo preenchido são preservados. Os catálogos
mantêm separados os sujeitos quando o código se repete em grupos diferentes.

Ao atualizar o índice, identificadores repetidos em caminhos diferentes recebem IDs locais
distintos e estáveis. IDs únicos já salvos, decisões de inclusão e anotações ficam associados
ao arquivo. O campo `source_run_id` conserva o identificador importado. Se um ID de treino
importado apontar para mais de uma gravação possível, o índice guarda o valor em
`unresolved_train_run_id` e pede a escolha de um `train_run_id` explícito.

Cada sinal requer seu par `_markers_`. Repetições têm timestamps diferentes e permanecem separadas; pastas como `IM_treino_2` também são reconhecidas. O catálogo mantém cada registro e o painel de grupo explicita a agregação por sujeito. O projeto participa da identidade; a seleção automática de calibração nunca atravessa projetos.

Sinal: `lsl_time_s` e colunas numeradas `ch1`…`chN` (incluindo `CH1_CAR`…`CHN_CAR`) ou rótulos de eletrodos do gravador, como `C3`, `Cz`, `C4`. Com rótulos, a ordem e a identidade vêm do cabeçalho. A escala continua configurável com `scale_to_volts`. Marcadores: `lsl_time_s`, `label` (ATTENTION, condição `_MI_STIM`, ATTEMPT, PAUSA/PAUSE/REST). A raiz antiga sem pasta de projeto continua sendo Brasil.

Brasil mantém o mapa de 15 canais: FC3, FCz, C5, C3, FC4, C1, CP3, Cz, C2, C4, CP1, CPz, CP4, CP2, C6.

Italia usa, na ordem, até 53 canais:

```text
Fp1 Fpz Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 M1 T7 C3 Cz C4 T8 M2
CP5 CP1 CP2 CP6 P7 P3 Pz P4 P8 AF7 AF3 AF4 AF8 F5 F1 F2 F6 FC3 FCz
FC4 C5 C1 C2 C6 CP3 CP4 P5 P1 P2 P6 FT7 FT8 TP7 TP8
```

Um canal além do mapa só é descartado como possível TRIGGER se estiver **inteiramente zerado**; a decisão fica no QC. Um extra não zerado ou sem identificação bloqueia a leitura, em vez de inventar um nome. Para outro arranjo, forneça `channel_names` no JSON. Menos canais pressupõe os primeiros N dessa lista; se houve remoção/reordenação física, forneça a lista exata. A montagem usa `colin27_1020`, com fallback `standard_1020` em versões anteriores do MNE.

### Metadados, comentários e ciclos

O índice importa o `dataset_index.csv` de aquisição do **new-real-time-bci** e os JSONs ao lado
de cada `*_signal_*.csv`. A tabela pode estar na raiz dos dados ou na subpasta do projeto.
A importação associa o registro por caminho, mantém o identificador de origem, registra condição
de feedback, etapa, horários, integridade, interrupções e comentário, e mantém campos adicionais
do catálogo. Em conflitos iniciais de comentário, vale o mais recente segundo `comment_updated_at`.
Uma atualização preserva a curadoria e vincula arquivos movidos quando existe um único
candidato com o mesmo nome dentro do mesmo projeto, grupo, sujeito e sessão. Alterações
de caminho ficam registradas em `previous_signal_path`. O batch confere o par sinal/marcadores
no disco antes de começar e lista os registros incluídos com arquivos ausentes em
`unavailable_control.csv`. O catálogo indica a indisponibilidade e reúne as análises
dos registros com arquivos presentes.
Registros sem decisão de inclusão começam excluídos. IDs de trials começam em zero.

A sessão é organizada por projeto → sujeito → sessão → ciclo → bloco → repetição/registro.
Uma sessão recente pode começar com olhos abertos/fechados, seguida de EM, IM,
online com feedback e online sem feedback. Etapas seguintes podem começar em IM.
Pastas ou títulos com `uma_perna`, `single_target`, `duas_pernas` ou `two_legs` identificam a
modalidade. As páginas exibem os blocos realmente encontrados, inclusive sessões de teste.
A ordem vem da aquisição quando disponível para a sessão inteira e dos timestamps nos demais casos.
Um IM repetido é um registro distinto. Um novo IM depois de um online sugere um novo ciclo,
marcado para revisão mesmo se uma das condições de feedback estiver ausente. O rótulo histórico `_PCA` segue o formato da
aquisição e representa `com_feedback`. Para um bloco online sem condição explícita, revise
`online_definir` diretamente na tabela.

Revise `cycle` e `train_run_id` no controle. Um ciclo confirmado e um único IM elegível permitem
uma associação identificada como proposta. Com ciclo desconhecido, um IM anterior único
com a mesma modalidade explícita pode ser associado. Em casos ambíguos, confirme
`train_run_id`. Vínculos exigem IM
incluído, disponível e anterior, no mesmo projeto, sujeito e sessão, sem conflito com ciclo
ou etapa de aquisição conhecidos. `train_proposal` e `link_status` explicam a decisão.

## Relatórios

Abra **`index.html` da pasta que o terminal indica em `Relatórios:`**. O catálogo apresenta
contagens e atalhos para o grupo e os sujeitos. Ao baixar o relatório no Streamlit, extraia o
ZIP inteiro para preservar a navegação offline.

- **Sujeito → Sessão → Bloco** leva às repetições, ao estado dos marcadores e às figuras individuais.
- **Grupo** agrupa painéis por projeto, grupo, montagem e protocolo, incluindo modalidade,
  condição de feedback, tipo de avaliação e fonte de repouso quando aplicável. Cada ponto é a
  mediana das repetições compatíveis de um sujeito. As caixas mostram IQR e os pontos preservam
  os valores reais.
- Os detalhes e as tabelas extensas ficam em seções recolhíveis ou CSVs. A maioria das figuras
  ocupa painéis lado a lado. As faixas e barras das médias identificam a medida de dispersão
  e a unidade observacional. O DP e o IQR aqui são descritivos.
- `<run_id>/check.html` abre diretamente a checagem de qualidade. `comparison.html` redireciona
  ao catálogo.

O snapshot mostra até **20 s do meio do bloco**, com canais em offset e escala comum em µV: antes cinza, depois vermelho. Apenas a mediana visual é removida. O desenho usa P99,5 para não ser dominado por extremos; valores fora do enquadramento não são alterados nos dados ou no QC. ERP e ERD têm classes separadas e escala comum entre canais. ERD/ERS mostra a linha zero em cada offset, sem mapa de trials de um único canal. A figura conjunta de épocas antes/depois não aparece na apresentação; `epoch_audit.csv` mantém a auditoria de rejeição; com inspeção detalhada, `epoch_audit.png` guarda a figura fora do HTML. O batch não apresenta tendências ERD/ERS; `erd_subjects.csv` mantém os valores por trial.

As tabelas mantêm os valores numéricos de BACC; a cor é apenas um auxílio. Figuras estáticas podem ser ampliadas. Timeline e PCA são interativos, offline, com zoom e legenda para isolar classes. Parâmetros de seleção, BACC e timeline ficam na mesma seção da combinação de features/classificador. A timeline usa a largura inteira dessa seção.

## Registros incompletos e olhos abertos/fechados

O relatório sinaliza a falta de BASELINE/BLOCK_END sem bloquear as tentativas internas com
estímulo e ATTEMPT válidos. Uma tentativa sem ATTENTION ainda pode fornecer as fases marcadas.
ERP e ERD com baseline de atenção exigem o intervalo de ATTENTION observado. Finais
truncados e sequências incompletas são auditados em `trials.csv` e `epoch_audit.csv`.
Uma pausa inferida por duração permite delimitar a janela de tarefa e fica identificada na
auditoria. A classe de pausa para classificação exige um marcador REST/PAUSE/PAUSA.

Atualize o índice para encontrar os blocos `Repouso_olhos` e revise a inclusão. Os marcadores
`EYES_OPEN`, `EYES_OPEN_END`, `EYES_CLOSED` e `EYES_CLOSED_END` delimitam a checagem espectral.
O trecho observável de um período final interrompido pode fornecer PSD descritiva. Quando
olhos abertos tem fronteiras explícitas, EEG coberto e janelas aprovadas, ele pode servir
de referência adicional para potenciais comparações espectrais da tarefa. O relatório usa o
repouso anterior compatível mais próximo, do mesmo sujeito e sessão, com a mesma seleção de
canais e taxa de amostragem compatível. `open_baseline_trials.csv` registra a variação
percentual da potência mu/beta e a origem. A referência externa atua só nessa análise
descritiva. Olhos fechados permanece uma checagem do sinal.

`REST_STIM` é o repouso instruído que possui marcador próprio. `REST` nos dados antigos
designa a pausa do protocolo; o estado real de repouso não é verificado. Os resultados de
pausa e repouso instruído aparecem separados, inclusive nos painéis de grupo.

## Processamento e baseline

Confirme `scale_to_volts`: o padrão `1e-6` presume CSV em **µV**; para volts, use `1.0`. Não se inferem unidades pela amplitude.

Eletrofisiologia: MNE FIR offline 0,5–45 Hz, notch opcional, referência média configurável, rejeição por pico a pico/flatness. Sem ICA automático ou interpolação de canais ruins. Os sanity checks incluem ruído de 50/60 Hz **antes da decimação**, variações relativas por canal, amplitudes e rejeições.

`analysis_decimation="auto"` usa um em cada dois pontos a partir de 250 Hz, após antialias Butterworth **causal** de ordem 8. Isso evita aliasing de frequências acima do novo Nyquist. `1` desativa; `2` força, desde que `h_freq` caiba no novo Nyquist. Taxas de origem/análise e fator ficam no relatório/QC; marcadores continuam no relógio original. A análise passa a usar o sinal antialiasado, inclusive nos snapshots; a triagem de ruído de rede usa o sinal de aquisição.

Por padrão, ERP e ERD referenciam **ATTENTION marcado**, do início de ATTENTION +100 ms até STIMULUS −100 ms, exigindo pelo menos 500 ms dentro do EEG. ERP é descritivo. ERD é normalizado por trial antes da média. Ambos auditam amplitude e flatness na baseline. O ERD também registra a potência de referência, sinaliza razões abaixo de 1% da mediana da época e conserva valores extremos definidos. ATTENTION não é repouso fisiológico: a interpretação é mudança em relação ao estado de atenção, não em relação à PAUSA.

É possível selecionar `erd_baseline_mode="preceding_pause"` (até 1,5 s na PAUSA anterior, margens de 250 ms) ou `"fixed"` (intervalo `baseline` do JSON, exigido dentro de PAUSA). Isso explica intervalos como −5 a −3,5 s: eram escolhidos na PAUSA anterior, não um deslocamento dos marcadores. A referência e os intervalos ficam explícitos no processamento/topografia; auditoria por trial em `baseline_audit.csv` e `erp_baseline_audit.csv`, sem tabela extensa na tela. Baseline inválida não é substituída silenciosamente por outra fase.

`active` define a janela de resumo/topografia; mu é [8,13) Hz e beta [13,30) Hz na grade TFR. Topografias indicam intervalo no ATTEMPT, bandas e referência; escalas são comuns e a cobertura limitada não equivale a uma digitalização individual.

## Features, classificadores, CV e teste online

TGSP = OAS → espaço tangente Riemann → StandardScaler. CSP usa regularização OAS → StandardScaler. Ambas podem alimentar **LDA**, **SVM linear** ou **SVM RBF**, identificados separadamente. Banco de bandas concatena features. Por padrão são comparados os três classificadores; o orçamento limita os candidatos por combinação features/classificador/protocolo.

Há resultados com papéis distintos:

1. **CV com parâmetros fixos:** cada candidato mantém janela, offset, bandas, features e classificador em todos os folds. Os mesmos conjuntos de trials são usados para todos os candidatos. Relatório geral mostra pontos por fold, boxplot quando há vários folds e média em losango. Janela fica no eixo x, offset nos painéis; bandas, features e hiperparâmetros distinguem condições sem linhas conectando-as. A chave comum aparece uma única vez em apêndice recolhido e em `parameter_combinations.csv`. A melhor média seleciona o modelo fixo de implantação. Esse resultado **é usado na seleção**; não é uma estimativa independente após escolher o melhor candidato.
2. **CV aninhada independente por bloco:** EM, IM e online têm busca interna e avaliação externa separadas. O parâmetro escolhido pode variar por fold externo porque cada treino é diferente. Ela continua como estimativa separada da estratégia de seleção, não substitui a comparação de parâmetros fixos.
3. **Online:** uma parametrização é escolhida usando apenas IM_treino anterior, ajustada no treino e aplicada ao bloco online. Métricas online e timeline usam o mesmo modelo fixo e o mesmo processamento causal. A fonte de treino fica registrada. A tabela audita a origem. A busca e calibração usam os dados do IM vinculado. Os online vinculados usam o mesmo modelo reconstruído no IM, com os mesmos canais,
parâmetros e definição de classes. Se um canal exigido estiver ausente ou excluído no
online, a transferência fica indisponível e a CV independente do bloco pode prosseguir. Como não se conhece necessariamente o modelo efetivamente usado na aquisição, esse teste continua identificado como **proxy de calibração anterior**.

Todos os splits e a calibração sigmoid separam **trials inteiros**. Janelas internas não são replicações independentes. Transformações aprendidas são ajustadas no treino. Candidatos precisam das classes e suporte temporal; falhas não são transformadas em resultados aprovados.

A timeline do modelo fixo processa o **sinal completo**, por janelas causais, inclusive antes/entre/depois das épocas; começa após a primeira janela completa, sem inventar suporte anterior. No IM_treino, a curva usa o modelo ajustado nesses dados e aparece como **in-sample, não validação**. Predições out-of-fold são exportadas separadamente. No online, a curva é de teste em bloco distinto. ATTEMPT é sombreado com classe e ID; as curvas alinhadas vêm dessa mesma timeline. Suavização causal é apenas visual; métricas e probabilidades exportadas não são suavizadas. O check registra correções de relógio. Uma lacuna detectada no fluxo de timestamps uniformes bloqueia o processamento daquele registro para preservar a descontinuidade.

## PCA exploratório em teste

Usa vetores **tangentes TGSP**: covariâncias OAS → referência Riemann → scaler → PCA. A referência, o scaler e o PCA são ajustados **somente no treino**; dados de teste são projetados por essas mesmas transformações. Isso mantém uma representação reproduzível, em vez de ajustar uma redução nova no teste.

São usadas janelas reais de até 1 s, passo 250 ms, dentro de `active`. É uma expansão de observações dependentes, sem gerar pontos sintéticos e sem aumentar o número de trials independentes. No IM/EM, há um split estratificado por trial; no online, usa-se IM_treino anterior. Poucos trials ou falta de canais comuns produzem indisponibilidade explícita.

O WAP compara a geometria sem alinhamento com recentragem usando uma calibração inicial
separada do teste. Neste projeto a pergunta é como os trials se distribuem sob uma referência
aprendida no treino. O proxy IM → online é avaliado sem adaptar a representação aos dados online.
O PCA é descritivo e usa épocas eletrofisiológicas, enquanto as métricas do modelo usam janelas
com filtragem causal.

Hover informa classe, trial e início da janela; cores saturadas identificam as classes. Não há linhas ligando janelas nem KDE. A legenda isola os pontos, o centroide e a elipse da classe. Centroide e covariância dão o mesmo peso total a cada trial, independentemente da quantidade de janelas. A elipse de um desvio-padrão descreve dispersão; não é intervalo de confiança de observações independentes. Com menos de três trials ou covariância singular, a elipse é omitida. `pca_windows.csv` registra os papéis e IDs; `pca_model.json` registra transformações e origem.

## CLI e validação

```bash
python analyze.py index --root /caminho/dados
python analyze.py check --root /caminho/dados
python analyze.py batch --root /caminho/dados --output analysis_outputs --mode both --protocols left_right reststim_move --compare-pipelines
# Retomar ou atualizar comentários: repita o mesmo comando.
# Ignorar os checkpoints: acrescente --force.
python analyze.py report --root /caminho/dados --subjects AB01 --sessions S1
python -m pytest -q
```

`--config` aceita JSON parcial; filtros `--subjects`, `--sessions`, `--blocks` e `--runs` não alteram o controle salvo. Pela CLI, selecionar `--runs` distingue projetos quando o código do sujeito se repete.

Testes sintéticos cobrem múltiplos sujeitos, repetições, sessão EM/IM/online com perda manual de canal, três classificadores, folds idênticos por parametrização, separação por trial, baseline ATTENTION, mapa Italia, decimação e PCA em teste. Não substituem validação de unidades, montagem e limiares nas gravações reais.


## Revisão de legibilidade e indicadores

A aba de resultados mostra um dashboard por registro com épocas totais/aceitas/rejeitadas,
exclusões, alertas, disponibilidade e links individuais/de sessão. O snapshot permanece no
HTML individual: cinza/vermelho, escala física comum, mediana removida apenas visualmente,
offset de 1,1 × P99,5 em µV. Não há normalização por canal nem alteração das amplitudes.
Tabelas têm linhas compactas, números legíveis e detalhes longos nos CSV/JSON de auditoria.
Identificação de projeto usa BR/IT quando necessária no cabeçalho.

Timelines e curvas médias aparecem somente para **TGSP + SVM RBF**. LDA, SVM linear e CSP
continuam nas comparações e exportações. A coluna `selection_cv_bacc` é a média dos folds
fixos do candidato implantado (seleção); `balanced_accuracy` é a CV aninhada ou o teste
online, conforme `validation`. Online tem um ponto por resultado, sem distribuição fictícia.
Inferência causal, modelo de treino anterior, predições OOF e suavização visual são preservados.
Ausência de classe tem status curto, como “Indisponível: REST_STIM ausente”; exceções completas
ficam em `classification_failures.json`. Erros com classes disponíveis permanecem identificados
como erros de execução, sem recodificação de classes ou substituição de protocolo.

**Qualidade descritiva:** amplitude robusta por canal = IQR × 0,7413 em µV; desvio em relação
à mediana dos canais dividido por IQR × 0,7413 entre amplitudes. |desvio| > 5 sinaliza revisão,
inspirado no critério de desvio do PREP, sem reproduzir todo o pipeline PREP e sem significado
clínico. Dispersão entre canais degenerada torna o desvio não mensurável. Sinal quase constante
usa pico a pico abaixo do `flat_uv` já configurado. Diferenças fisiológicas, referência e a
cobertura central limitada também alteram amplitude: nenhum alerta exclui canais.
A potência estreita 50/60 ±1 Hz usa Welch na aquisição, antes de antialias/low-pass;
sem pelo menos 2 s e Nyquist acima de 61 Hz, o indicador conjunto é indisponível, nunca zero.
A tabela compacta e `channel_quality.csv` preservam unidades e contribuição nas rejeições;
não se cria um escore global de qualidade.

**Potência absoluta:** PSD Welch em µV²/Hz, Hann de 1 s (ou a duração disponível),
sobreposição 50%. Espectrograma STFT com a mesma densidade, Hann de 1 s e sobreposição
75%, alinhado a ATTEMPT, em subplots C3/Cz/C4 quando disponíveis. Média entre épocas
em potência linear antes de 10 log10, em dB re 1 µV²/Hz; mesma escala entre canais/classes.
São análises do EEG limpo aceito, sem normalização por baseline: não são ERD/ERS nem
“PSD Morlet”. A referência ATTENTION/PAUSA selecionada continua explícita em ERD/ERS.

**CSD/Laplaciano:** não foi acrescentado filtro espacial. O MNE implementa um Laplaciano
por splines esféricas no sinal, com posições válidas, esfera e regularização; não é suavização
de imagem. A derivada espacial depende da cobertura e dos vizinhos, sobretudo nas bordas.
Os 15 canais centrais do Brasil não oferecem cobertura suficiente para recomendar CSD
como padrão. Os até 53 canais Italia oferecem maior cobertura, mas exigem confirmar posições,
referência de aquisição, canais perdidos, ajuste da esfera e estabilidade em relação à
montagem/regularização antes de validar uma opção exploratória. Posições de template não
substituem digitalização individual. CSD mudaria unidades e precisaria de estimativa de potência
posterior e validação próprias; classificação e análise padrão ficam preservadas.

### Referências de implementação consultadas

- [new-real-time-bci, catálogo em `989f333`](https://github.com/seidikun2/new-real-time-bci/blob/989f333/bci_core/catalog.py) — esquema de registros, JSON adjacente, revisões e exportações de comentários.
- [WAP-China-Analysis, eletrofisiologia em `c2413ab`](https://github.com/seidikun2/WAP-China-Analysis/blob/c2413ab/wap/electrophysiology.py) — potência, Morlet e auditoria de baseline.
- [WAP-China-Analysis, representação](https://github.com/seidikun2/WAP-China-Analysis/blob/c2413ab/wap/representation.py) e [alinhamento](https://github.com/seidikun2/WAP-China-Analysis/blob/c2413ab/wap/alignment.py) — referência ajustada no treino e calibração de domínio separada do teste.

### Fontes científicas e técnicas consultadas

As fontes abaixo documentam as escolhas de qualidade e apresentação:

- [Tutorial oficial MNE de canais ruins, fonte](https://github.com/mne-tools/mne-python/blob/main/tutorials/preprocessing/15_handling_bad_channels.py): marcação manual em `info['bads']` e inspeção sem apagar sinais.
- [Implementação/documentação oficial MNE CSD](https://github.com/mne-tools/mne-python/blob/main/mne/preprocessing/_csd.py): splines esféricas, esfera, posições, regularização, tratamento de canais ruins; referências Perrin e Kayser/Tenke citadas ali.
- [Implementação PyPREP de canais ruidosos](https://github.com/sappelhoff/pyprep/blob/main/pyprep/find_noisy_channels.py), `find_bad_by_deviation` e `find_bad_by_nan_flat`: IQR robusto, desvio e sinal quase constante. O artigo [PREP, Bigdely-Shamlo et al. (2015)](https://doi.org/10.3389/fninf.2015.00016) é referência de contexto, não uma leitura integral realizada nesta revisão.
- Docstrings instaladas de `scipy.signal.welch` e `scipy.signal.spectrogram` (SciPy 1.18.1): densidade, unidades e janelas; [página oficial Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html).

Validação usa dados sintéticos: múltiplos sujeitos, repetições, IM/online, classes ausentes,
janelas/offsets/bancos de bandas e modelos diferentes. Não há gravações reais neste checkout;
isso não valida fisiologia, unidades da aquisição ou adequação de limiares em dados reais.


O agente de comunicação científica deste projeto fica em
`.codex/agents/comunicacao-cientifica.toml`, com instruções para revisar a navegação,
a apresentação dos resultados e a interpretação da dispersão.
