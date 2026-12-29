# Albert Einstein AI — Deriv Even/Odd

Aplicação web mobile-first para análise de contratos Digit Even / Digit Odd nos ativos sintéticos da Deriv. O motor roda no servidor Render, recebe os ticks da conexão do navegador e mantém execução automática limitada a contas DEMO. O nome Albert Einstein é a identidade do projeto, não uma promessa de inteligência infalível: sequências de Even/Odd podem ser aleatórias e não há garantia de vantagem ou lucro.

## Arquitetura

### Dezoito agentes especializados

O motor possui 18 MLPs online independentes (19 entradas, 8 neurônios ocultos e 1 saída): seis agentes principais e doze agentes-sombra (seis direcionais e seis de contestação), distribuídos pelas janelas de 10, 25, 50, 75, 100 e 1.000 ticks. Cada rede possui máscara de características, escalas e hiperparâmetros próprios. O feedback é prequential: o modelo só recebe o rótulo real depois de a previsão ter sido emitida.

Os seis agentes principais preservam o quorum direcional: pelo menos 4 de 6 votos definem PAR ou ÍMPAR. Os seis têm o mesmo peso e formam o modelo-base. Além da contagem, o motor calcula a mediana das seis probabilidades (robusta a um valor extremo isolado), a média, o desvio absoluto mediano (MAD) e um índice de consenso. O índice combina 70% da fração de votos e 30% do suporte direcional da mediana; é um indicador de concordância, **não** uma probabilidade de acerto ou lucro. A mediana precisa confirmar o lado aprovado pelos votos. Os doze agentes direcionais/de contestação e o Conselho continuam aprendendo e sendo avaliados, mas formam apenas o Challenger: não influenciam a probabilidade ativa até o Professor Einstein promovê-lo após comparação prequential pareada, com pelo menos 250 resultados fora da amostra e limite inferior Newey–West HAC acima da margem definida. Eles não votam no quorum.

### Fila financeira durável no navegador

Os resultados DEMO são gravados primeiro em IndexedDB, com fallback compatível para a antiga fila do `localStorage`. A fila antiga é migrada para IndexedDB antes de remover sua cópia local. O estado do martingale também recebe cópia no IndexedDB, com restauração pela versão mais recente. O motor só atualiza o P/L e o nível do martingale depois que o resultado foi protegido localmente; se os dois armazenamentos falharem, o contrato permanece pendente e novas entradas são bloqueadas. Resultados já guardados continuam sendo reenviados com retentativas exponenciais; enquanto houver fila pendente, novas operações não são iniciadas. A confirmação do Professor Einstein no servidor é separada da gravação local.

### Analista Estatístico Einstein — leitura de dígitos

O analista estatístico acompanha, separadamente da janela escolhida no gráfico, as seis janelas de 25, 50, 75, 100, 250 e 1.000 dígitos. Em cada uma calcula contagens de 0 a 9, percentuais, entropia de Shannon (normalizada), concentração/desvio em relação à distribuição uniforme e sequências de paridade. Compara as janelas usando distância de variação total; como as janelas móveis se sobrepõem, essas diferenças são **descritivas**, não testes de significância nem evidência isolada de tendência.

A matriz 10×10 registra o dígito seguinte observado após cada dígito anterior. A estimativa condicional usa suavização Beta(10,10), reduzindo extremos de amostras curtas; a mistura candidata exige pelo menos 30 transições anteriores para o dígito condicionante. O painel apresenta uma tabela percentual dígito × janela e uma matriz visual 10×10 de transições, informa o número de transições e evita atravessar lacunas de sequência. Frequências passadas não significam que um dígito esteja atrasado ou prestes a aparecer.

O módulo avalia em paralelo uma mistura candidata de 5% (analista + 95% probabilidade-base) contra a probabilidade-base em previsões pareadas e cronológicas. A estimativa do analista isolado é exibida apenas como diagnóstico. Cada previsão é congelada antes do tick-alvo; só recebe resultado depois que o tick real chega. No replay histórico, a validação do analista é zerada na fronteira do bloco de teste temporal, preservando o treino anterior e pontuando somente os resultados posteriores. São necessários pelo menos 250 resultados OOS, melhoria média de Brier de pelo menos 0,002 e limite inferior do intervalo Newey–West HAC de 95% (até 10 defasagens) acima de 0,001 para ativar a contribuição. A influência máxima é 5% da probabilidade, e um rollback automático remove a influência se a evidência se inverter. O quorum direcional principal de 4/6 permanece intacto; o analista não adiciona votos e não cria uma regra separada de operação. O estado, transições e validação são gravados junto com o estado neural existente em `neural_states`, sem tabela ou segredo adicional.

### Conselho Einstein e aprendizado contextual

O Conselho Einstein aprende com o erro conjunto dos seis agentes principais e compõe o Challenger, não o modelo-base. Sua influência só pode entrar em produção depois de o Challenger completo superar o baseline em teste pareado fora da amostra. O bandido contextual acompanha recompensas para PAR, ÍMPAR e AGUARDAR após o resultado real e exibe uma recomendação diagnóstica; não tem autoridade para vetar nem alterar uma direção aprovada pelo quorum 4/6. A decisão direcional continua pertencendo exclusivamente ao sinal dos seis agentes principais.

### Professor Einstein — auditoria e meta-aprendizado

O Professor Einstein é uma camada de auditoria independente. Depois que o tick seguinte revela o resultado, ela avalia cada previsão individual dos 18 agentes neurais e do Digit Statistician (19 agentes avaliados) por acurácia e Brier, registra confiança excessiva, identifica os melhores e os que precisam de revisão e guarda experiências recentes. Os indicadores são separados por agente, ativo e contexto aproximado (equilíbrio par/ímpar, taxa de transição, dispersão/confiança e alinhamento entre direção e contestação).

### Arena Prequential — registro e avaliação independente dos 18 agentes

A Arena congela os 18 snapshots de previsão (seis principais, seis direcionais e seis de contestação) antes de conhecer o tick-alvo. Cada snapshot só é resolvido quando chega exatamente o tick seguinte. Lacunas de sequência são descartadas sem pontuação, identificadores resolvidos não podem ser contados novamente e o estado pendente sobrevive à reinicialização junto com a sessão neural. Quando o navegador ressincroniza o histórico e reinicia sua sequência local, a Arena abre um novo ciclo numerado sem apagar as métricas acumuladas; o replay do banco ordena os registros por data e hora e confere se cada alvo era o sucessor real da previsão.

O relatório mede cada agente e cada contexto separadamente por número de previsões, acurácia, Brier, log loss e calibração por faixas (ECE). Também mantém uma memória limitada de erros, marcando erros de alta confiança. Cada snapshot recebe um hash e os eventos resolvidos alimentam um digest encadeado. O endpoint `POST /api/neural/arena` reexecuta o histórico salvo em ordem cronológica de criação e confere a sequência-alvo original, inclusive após reinícios da sequência do navegador; o painel permite solicitar esse replay e comparar seu digest.

A Arena também compara, tick a tick, duas agregações dos mesmos seis agentes principais: mediana (modelo-base atual) e média aritmética (controle). Ambos recebem exatamente os mesmos snapshots e o mesmo dígito-alvo; são exibidos acurácia, Brier, vitórias/empates e um intervalo Newey–West HAC de 95% sobre as últimas 250 diferenças pareadas. Essa comparação é somente diagnóstica: não troca automaticamente a agregação, não altera o quorum 4/6 e não demonstra vantagem futura. A interpretação de uma possível vantagem requer amostra cronológica real e validação prospectiva em DEMO.

A qualificação de 250 amostras é um rótulo de evidência, não uma autorização de influência. A Arena permanece `DIAGNOSTIC_ONLY`: não ajusta pesos, não muda a previsão, não interfere no quorum 4/6 e não autoriza nem bloqueia compras. Sua entrega imediata é uma melhoria de observabilidade e disciplina de avaliação, não uma melhoria de acurácia já demonstrada. O banco armazena a sequência-alvo em `resolved_seq` para auditoria temporal. Registros antigos sem snapshots de agentes são identificados como incompletos, não reconstruídos por inferência.

#### Digit Statistician — especialista em estatística de dígitos

O especialista começa pelo histórico de ticks já recebido e recalcula as janelas de 20, 50, 100, 250, 500 e 1.000 observações. Em cada janela produz frequências dos dez dígitos, probabilidades multinomiais suavizadas, entropia, desvio máximo e estatística qui-quadrado (com p-valor somente quando as frequências esperadas permitem o teste). Também constrói a matriz de transição 10×10, probabilidades condicionais suavizadas, lacunas desde a última aparição de cada dígito, autocorrelação de paridade e comparação de distribuição entre janelas.

O vetor numérico, o contexto estatístico e a estimativa PAR/ÍMPAR são enviados ao Professor como `statistician:0`. O Professor só calcula acerto, Brier e desempenho contextual depois que o próximo tick chega; os dados são persistidos na memória pareada. Nesta fase, o especialista é diagnóstico: não integra a probabilidade baseline/challenger, não vota no quorum 4/6 e não influencia a decisão de compra. As janelas se sobrepõem e os desvios históricos não provam que um dígito atrasado esteja mais perto de aparecer.

O modelo-base usa somente os seis agentes principais com pesos iguais; Brier recente, sequência curta de acertos, número de parâmetros ou complexidade não dão vantagem individual. Os doze agentes direcionais/de contestação e o Conselho Einstein formam um desafiante experimental que pode usar pesos individuais e contextuais aprendidos prequentialmente. Base e desafiante são pontuados sobre os mesmos resultados futuros, sob o mesmo quórum direcional. A promoção exige ao menos 250 previsões pareadas fora da amostra, melhoria média mínima e limite inferior conservador Newey–West HAC acima da margem definida. Ao restaurar um estado criado pela política de mistura anterior, o sistema mantém os pesos e as métricas individuais dos agentes, mas reinicia a comparação pareada e volta ao modelo-base; o desafiante precisa conquistar novamente a promoção. Se um desafiante promovido perder a vantagem com evidência suficiente, o sistema pode voltar automaticamente ao modelo-base. Consultar o painel não fabrica feedback nem aumenta o número de amostras.

O detector de regime compara blocos recentes de Brier com o bloco anterior e sinaliza aquecimento, estabilidade, observação ou possível degradação. O diagnóstico é um alerta estatístico, não prova de que o mercado mudou nem sinal de negociação.

### Supervisor Einstein — seis evoluções sob evidência

O módulo `einstein_intelligence.py` adiciona uma camada de análise que não cria um 19º agente e não substitui as seis redes principais nem o quorum 4/6. Os diagnósticos são recalculados na inicialização a partir do replay cronológico e, durante a sessão, após cada resultado resolvido.

1. **Analisador de contribuição (ablação):** retira matematicamente um agente por vez e depois um grupo por vez, reconstruindo o modelo-base dos seis agentes principais e a mistura candidata 60/20/20 do Challenger, os pesos efetivos do Challenger e a contribuição do Conselho, mantendo fixo o ajuste externo do analista estatístico. O painel compara a probabilidade reconstruída com a previsão efetivamente produzida e exibe o erro máximo; qualquer divergência acima de 1e-6 marca a análise como `RECONSTRUCTION_CHECK_REQUIRED`. Compara a mudança no Brier em previsões OOS pareadas, com intervalos Newey–West HAC. O relatório é diagnóstico: não apaga, repondera nem promove agentes automaticamente.
2. **Calibração probabilística e incerteza:** mostra Brier, log loss, ECE/MCE, confiabilidade por faixa de probabilidade e intervalo de Wilson. O agente de incerteza mede dispersão, entropia e divergência entre os 18 sinais; ele não inverte nem veta a direção.
3. **Inteligência de regime:** compara blocos cronológicos de Brier com erro-padrão HAC e sinaliza estabilidade, observação ou possível drift. É um alerta, não uma previsão de regime nem um bloqueio de operação.
4. **EV conservador (diagnóstico):** usa previsões resolvidas próximas à probabilidade da decisão atual e da mesma direção (PAR ou ÍMPAR), estima a taxa empírica de acerto e calcula o limite inferior conservador combinando Wilson de 95% e Newey–West HAC. Ao chegar uma proposta real da Deriv, calcula `EV = p_inferior × payout_bruto − preço_de_entrada`. O cálculo, a margem de 2%, as amostras comparáveis e o status de evidência continuam sendo exibidos e auditados, mas são exclusivamente diagnósticos: não autorizam, bloqueiam nem mudam a direção de uma compra.
5. **Professor Einstein com HAC:** a promoção/rollback do desafiante deixa de assumir erros independentes e passa a usar Newey–West HAC com até 10 defasagens, mantendo os limites de melhoria que já existiam. O estado antigo continua sendo restaurável; a nova métrica é identificada no relatório como HAC.
6. **Inteligência econômica e integridade:** resume lucro, stake, retorno sobre stake, EV previsto e diferença entre resultado real e esperado; recalcula a identidade do EV e detecta IDs duplicados/inconsistências. O backend informa explicitamente que liquidações recebidas do navegador/Worker não são reconsultadas de forma independente à Deriv.

O replay histórico continua sendo walk-forward: o bloco inicial treina o modelo, as métricas da validação são limpas na fronteira e o bloco seguinte é pontuado somente após cada resultado real. O relatório completo (incluindo ablação) é calculado uma vez ao concluir o bloco OOS, não repetido em cada tick interno do replay; durante a sessão ao vivo, o Supervisor atualiza a cada novo resultado resolvido. O relatório da validação e a janela prequential são guardados para a sessão nova. Quando já existem pesos ativos, o replay de ressincronização é apenas diagnóstico e não substitui as previsões avaliadas do modelo ativo.

A amostra mínima de 30 previsões comparáveis continua sendo usada pelo relatório de EV; se o histórico for curto, o diagnóstico informa evidência insuficiente sem inventar confiança nem usar previsões in-sample. Essa insuficiência não bloqueia a compra. Não há espera artificial de 250 ticks para produzir a direção: o sinal é o resultado atual do ensemble, e `WAIT` significa não comprar. Os critérios de 250 amostras que pertencem ao aprendizado/promoção dos módulos continuam inalterados.

**Critério de melhoria:** nenhuma dessas mudanças deve ser divulgada como aumento de inteligência, acurácia ou rentabilidade só por estar implementada. É necessário comparar a arquitetura-base e a candidata nos mesmos testes cronológicos independentes, sem vazamento temporal, depois observar evidência prospectiva em DEMO. Até cumprir os dois estágios, o Supervisor classifica os módulos como diagnósticos/experimentais; ablação, regime e incerteza não alteram a política de decisão.

### Auditoria financeira DEMO

Quando um contrato da Deriv é liquidado, o navegador envia ao servidor o identificador do contrato, a direção, a stake, a probabilidade prevista para o lado escolhido, os votos, o preço de entrada, o pagamento ofertado e o lucro/prejuízo recebido no evento de liquidação. O Professor calcula valor esperado aproximado com a probabilidade prevista e o pagamento ofertado, Brier dos contratos executados, resultado por contexto e direção e desempenho por faixa de confiança. O resultado é gravado em trade_outcomes e na memória do Professor, com proteção contra duplicação pelo identificador do contrato. Essa camada armazena o valor reportado pelo navegador, mas não reconsulta a conta nem valida o contrato diretamente com a Deriv no backend; portanto, os indicadores financeiros dependem do evento recebido pelo cliente. Taxa de acerto direcional, Brier e lucro/prejuízo são métricas diferentes: uma previsão correta não é automaticamente uma operação lucrativa. O endpoint não recebe PAT nem senha.

### Máquina do Tempo

1. A interface solicita até 1.000 ticks históricos da Deriv usando `ticks_history`.
2. O motor mantém os ticks recebidos como contexto de mercado e processa até os 600 mais recentes no replay, priorizando a latência.
3. As seis janelas começam a gerar previsões com 25 ticks de contexto. Quando há histórico suficiente, o replay separa treino e teste em ordem cronológica, com pelo menos 25 ticks de contexto e 100 resultados de treino antes do bloco de teste. A quantidade de previsões OOS depende do histórico disponível; não existe mínimo de 250 previsões.
4. Uma previsão só é avaliada quando chega o tick seguinte. O resultado não é usado antes de acontecer.
5. O painel da Máquina do Tempo é diagnóstico: apresenta a quantidade de previsões fora da amostra, acerto direcional e desempenho das decisões 4/6. Não usa Brier nem Wilson e não aprova nem bloqueia operações.

A decisão direcional da compra usa somente `ensemble.decision`: `EVEN` solicita PAR, `ODD` solicita ÍMPAR e `WAIT` não compra. O quorum 4/6 e a confirmação pela mediana fazem parte da própria geração da previsão. Não há espera artificial de 50 avaliações por rede, nem filtro de Brier, EV ou conclusão da Arena para liberar uma direção. As seis janelas precisam apenas do contexto inicial de 25 ticks para calcular os seis sinais. EV, Brier, calibração, Máquina do Tempo, Arena e recomendação do bandido são diagnósticos e não autorizam nem vetam a compra. Continuam ativos os controles operacionais e de integridade: conta DEMO, conexão/sincronização, cotação válida, uma posição por vez, saldo, stake, limite de perdas, martingale e proteções contra compra incerta.

O monitor ao vivo da Máquina do Tempo passa a exibir métricas desde o primeiro resultado resolvido, sem exigir uma amostra mínima para autorizar entradas. O replay histórico continua respeitando a ordem temporal e não reutiliza o futuro para treinar previsões anteriores.

### Execução e controles

- A análise de mercado é recebida em cada tick; previsões atrasadas acumuladas em lotes não são executadas retroativamente.
- A ordem usa `DIGITEVEN` ou `DIGITODD`, duração de 1 tick, depois de consultar a proposta da Deriv.
- A direção da compra segue somente o resultado da previsão: `EVEN` solicita `DIGITEVEN`, `ODD` solicita `DIGITODD` e `WAIT` não envia proposta. A proposta da Deriv continua sendo validada quanto a cotação, preço, payout, saldo e stake; EV, Brier, Wilson, HAC e demais métricas permanecem nos relatórios diagnósticos e não vetam nem trocam a previsão.
- Uma única posição/proposta por vez, pausa após três perdas seguidas, limite de perda da sessão e martingale limitado a dois aumentos.
- O envio de proposta tem intervalo local mínimo de 2,8 segundos. Mesmo com esse limite, o contrato aberto, a rede do celular e a resposta da Deriv podem impedir uma ordem por tick.
- Ping WebSocket a cada 30 segundos, watchdog de ticks, reconexão contínua com espera exponencial, ressincronização da fila neural e preservação da intenção de automação durante falhas transitórias. O automático só é desligado por comando do usuário ou por uma trava de proteção (limite de perda, stake inválida, saldo insuficiente ou falha ao proteger um resultado).
- No modo de análise pública, o navegador continua recebendo ticks. O código do **Worker DEMO em nuvem** (`server_runner.py`) existe, mas não é provisionado pelo Blueprint Free. O modo navegador exige que a página/PWA permaneça aberta e conectada; desligar o celular encerra o fluxo de ticks do navegador.
- O projeto filtra contas demo no backend e recusa URLs WebSocket que não sejam o endpoint demo atual.

### Worker DEMO em nuvem (execução independente do celular)

O worker é um processo Render separado que mantém o WebSocket autenticado da Deriv. Ele envia os ticks ao motor neural existente por meio de `/api/neural/tick`, executa propostas/compras e acompanha o encerramento dos contratos. Os pesos e a memória continuam na mesma sessão `client_id + símbolo` já mantida pelo PostgreSQL, evitando um segundo modelo independente.

- O painel envia o PAT por HTTPS apenas ao iniciar o worker. O backend valida a lista de contas e aceita somente a conta identificada como DEMO; o PAT é armazenado criptografado com Fernet no PostgreSQL. A chave de criptografia e a chave interna worker/API são geradas pelo Render no grupo de segredos e compartilhadas com os dois serviços.
- O endpoint WebSocket é validado estritamente como `wss://api.derivws.com/trading/v1/options/ws/demo?otp=...`. A URL `real` nunca é aceita pelo worker.
- A operação automática começa assim que uma conta DEMO é conectada e a conexão com a Deriv é confirmada. Não existe chave de ativação automática no painel. **Parar bot** continua disponível como pausa manual de emergência; **Desconectar** solicita encerramento depois que um contrato aberto for liquidado.
- O worker mantém no PostgreSQL a sessão financeira (P/L, vitórias/derrotas, nível do martingale, contrato aberto e IDs já liquidados). O painel lê o status e os pesos do servidor periodicamente. A chave de controle retornada ao navegador é independente do PAT.
- Se a confirmação de uma compra ficar incerta por queda de conexão, o worker entra em revisão manual e bloqueia novas compras. Não repete automaticamente uma ordem potencialmente já aceita.
- O Worker é um serviço separado e exige plano de computação pago do Render. A configuração atual deste repositório mantém somente o serviço web no plano Free e não cria nem atualiza um Worker pago. Para executar o Worker no futuro, é necessário ativá-lo deliberadamente em um ambiente com cobrança autorizada; isso não faz parte da publicação Free.

Endpoints adicionais:
- `POST /api/runner/start`: valida a conta DEMO, protege o PAT e cria uma sessão com operação automática ativada.
- `POST /api/runner/control`: inicia, pausa ou solicita desconexão usando a chave privada de controle.
- `POST /api/runner/status`: consulta estado, saldo, contrato aberto, última atualização e estado financeiro.
- `POST /api/runner/internal/lease` e `/api/runner/internal/update`: interface autenticada usada somente pelo processo worker.

### Endpoints do Professor Einstein

- `POST /api/neural/audit`: devolve os indicadores, os 18 relatórios de agentes, a memória de experiências, o estado do desafiante, a detecção de regime e os resultados financeiros DEMO.
- `POST /api/neural/trade_result`: registra uma liquidação DEMO recebida pelo navegador. Campos: `client_id`, `symbol`, `contract_id`, `forecast_id` opcional, `direction` (`EVEN` ou `ODD`), `stake`, `profit`, `context_key`, `prediction_probability`, `ask_price`, `payout` e `votes_for`.

A promoção do desafiante altera apenas a combinação probabilística; o quorum direcional original 4/6 continua determinando PAR/ÍMPAR/AGUARDAR. O aprendizado usa somente resultados já observados. A memória contextual é uma aproximação agrupada de cenários, não uma afirmação de que padrões repetidos determinem o próximo tick.

## Estrutura

```text
Albert_Einstein_Deriv/
├── main.py
├── server_runner.py
├── digit_analyst.py
├── einstein_auditor.py
├── einstein_intelligence.py
├── requirements.txt
├── render.yaml
├── Procfile
├── .python-version
├── .gitignore
├── README.md
├── static/
│   ├── index.html
│   ├── manifest.webmanifest
│   ├── sw.js
│   └── icon.svg
└── tests/
    └── test_engine.py
```

## Publicar usando somente o celular Android

O processamento do modelo roda no servidor Render; o celular abre o painel no Chrome. Não é necessário instalar Python no Samsung.

1. Baixe o ZIP do projeto e extraia pelo aplicativo **Meus Arquivos** do Android.
2. Abra o repositório GitHub conectado ao Render no Chrome. Na raiz do repositório, substitua `main.py` pelo arquivo novo.
3. Abra a pasta `static` do mesmo repositório e substitua `index.html`, `manifest.webmanifest`, `sw.js` e `icon.svg` pelos arquivos da pasta `static` do ZIP.
4. Confirme o commit no GitHub. O Render deve iniciar um novo deploy automaticamente. Aguarde o status **Live**.
5. Abra a URL `onrender.com` no Chrome do celular. No menu ⋮, use **Adicionar à tela inicial** ou **Instalar app**.
6. Toque em **Conectar análise grátis**, escolha o ativo e aguarde o carregamento do histórico e da Máquina do Tempo.
7. Para operar em DEMO, abra **Conectar conta demo**, informe App ID e PAT com permissão `trade`, carregue as contas e selecione uma conta DEMO. A operação automática inicia após a conexão e a sincronização dos ticks; use **Parar bot** somente para pausar manualmente.

Se o GitHub mostrar conflito ou o Render não publicar, não apague o repositório. Confira os logs do deploy e confirme que `main.py` está na raiz e `index.html` dentro de `static/`.

## Persistência PostgreSQL externa (sem Render Disk)

O serviço Render pode continuar no plano Free. Para manter pesos e histórico entre reinicializações e deploys, configure um PostgreSQL externo e informe a URL de conexão na variável secreta `DATABASE_URL` do serviço Render.

O projeto é compatível com PostgreSQL (via Psycopg 3) e cria automaticamente duas tabelas:

- `neural_states`: um estado por identificador de cliente e ativo, contendo contexto, pesos e momentum das 18 MLPs, Conselho Einstein, bandido contextual, Professor Einstein, memória contextual, comparações do desafiante, métricas e previsões pendentes.
- `forecasts`: previsões, resultados reais, métricas de avaliação e snapshot de auditoria individual em `audit_json`.
- `trade_outcomes`: liquidações DEMO confirmadas, com identificador idempotente de contrato, direção, stake, lucro/prejuízo e horário.

Cada tick confirma a atualização dos modelos e os eventos de previsão na mesma transação do banco. O estado não fica aguardando um lote de dez ticks. O servidor recupera as sessões automaticamente ao iniciar. Um JSON antigo em `/var/data` ou `/tmp` também é importado uma vez, quando ainda não existe estado no banco.

### Configuração usando Neon Free

1. Crie um projeto PostgreSQL no [Neon](https://console.neon.tech/).
2. No painel do Neon, abra **Connect**, ative **Connection pooling** e copie a connection string agrupada (o hostname contém `-pooler`). Mantenha os parâmetros SSL fornecidos. Essa é a opção recomendada para aplicações web e ajuda a reduzir problemas com limites e ciclos de conexão.
3. No Render, abra o serviço `albert-einstein-deriv` e acesse **Environment**.
4. Adicione `DATABASE_URL` e cole a connection string. Não coloque essa URL no GitHub, no código, em prints ou em mensagens.
5. Salve a variável e faça **Manual Deploy → Deploy latest commit**.
6. Abra `https://SEU-SERVICO.onrender.com/api/health` e confira `prediction_storage.database_backend`. O valor esperado é `postgresql`, com `database_connected: true`.
7. No painel, confira o status da seção de histórico. Depois do primeiro tick salvo, ele deverá indicar armazenamento durável confirmado.

O plano Free do Neon tem limites mensais de computação, armazenamento e transferência, e o banco pode suspender o compute após inatividade. Monitore o uso no painel Neon. Sessões de operação muito longas ou frequentes podem exceder os limites gratuitos. O plano Free do Render também pode suspender o serviço web por inatividade; PostgreSQL preserva os dados, mas não mantém o bot recebendo ticks enquanto a interface e o servidor estão desconectados.

### Comportamento de contingência

Se `DATABASE_URL` estiver ausente ou a conexão PostgreSQL falhar, o sistema continua tentando usar SQLite local para não tornar o painel indisponível. Nesse modo, a API de saúde e o painel exibem um aviso de armazenamento temporário e `durable_across_redeploys` fica `false`. Não considere esse modo seguro para preservar pesos após reinicializações.

O Render Blueprint declara `DATABASE_URL` como `sync: false`, mas em um serviço que já existe essa variável deve ser adicionada manualmente no painel Environment. O arquivo YAML nunca contém credenciais.

O Blueprint atual declara apenas o serviço web no plano Free. Não há serviço Worker pago nele. Portanto, o painel no Free não mantém ticks ou operações quando o navegador é fechado ou o celular é desligado.

## Recuperação de resultados financeiros DEMO

Quando um contrato é liquidado, o navegador grava primeiro o payload do resultado numa fila local (localStorage) e só então tenta enviá-lo para `/api/neural/trade_result`. Falhas de rede, HTTP 5xx, 408, 425 e 429 mantêm o item pendente e acionam novas tentativas com espera progressiva (de 2 segundos até 5 minutos). A fila é retomada quando a conexão volta, quando a página ganha foco e quando o painel é aberto novamente.

Respostas HTTP não temporárias (por exemplo, validação 4xx) ficam retidas para revisão, sem serem descartadas. O botão **Tentar reenviar resultados pendentes** permite uma nova tentativa manual. A fila é limitada a 500 itens para proteger o armazenamento do navegador; se não for possível salvar um novo resultado localmente, novas entradas automáticas são pausadas.

No servidor, a tabela `trade_outcomes` usa a chave única `(client_id, symbol, contract_id)`. O registro financeiro e o snapshot do Professor Einstein são gravados na mesma transação: se o banco falhar, o endpoint responde HTTP 503 e a fila do navegador conserva o item para reenvio. Reenvios de um contrato já confirmado são reconhecidos como duplicados e não aumentam os totais novamente.

A fila depende do armazenamento local do mesmo navegador e perfil. Ela não executa tarefas enquanto o navegador/PWA está totalmente encerrado; nessa situação, os resultados permanecem guardados e serão reenviados quando o painel for aberto novamente. Limpar os dados do site ou trocar de navegador/dispositivo pode apagar a cópia local ainda não confirmada. A fila é uma proteção contra falhas temporárias, não substitui um PostgreSQL durável.

## Resultado da sessão e identidade visual

O cartão **Resultado da sessão · P/L** possui a ação **Zerar P/L**. A confirmação zera somente o P/L local daquela combinação de conta DEMO e ativo, grava o novo valor no armazenamento do navegador e pausa a automação. O saldo da conta Deriv, contratos já executados, contagem de operações, vitórias/derrotas, nível do martingale, histórico, pesos, previsões e memória financeira do Professor Einstein não são apagados. Como o limite de perda da sessão usa o P/L, a referência desse limite também recomeça em zero; revise o limite e reative o bot manualmente.

O botão fica indisponível enquanto houver uma proposta, compra pendente ou contrato aberto, para não dividir o resultado de uma operação em duas sessões.

A interface usa um layout de terminal de negociação inspirado em padrões visuais da Deriv (barra de mercado, navegação, painel principal e controles laterais), mantendo o nome e a identidade próprios do Albert Einstein AI. Não replica o logotipo ou uma cópia pixel a pixel da plataforma Deriv.

## Recuperação automática do motor neural

As rotas de replay, previsão, auditoria e gravação que executam cálculo de CPU ou I/O síncrono são handlers `def` do FastAPI. Assim, o framework as despacha no thread pool em vez de bloquear o event loop que atende o health check e outras conexões.

Se uma chamada do motor neural falhar ou uma resposta indicar dessincronização, o painel pausa imediatamente novas entradas e verifica `/api/health` com timeout e espera progressiva (até 30 segundos). Quando o serviço volta, envia os últimos 1.000 dígitos conhecidos para `/api/neural/seed`, reconstrói o contexto e processa os ticks acumulados. A operação automática DEMO só é retomada após confirmação da sincronização; se ela não for possível, o bot permanece bloqueado e continua tentando.

A conexão WebSocket com a Deriv também usa novas tentativas automáticas com espera progressiva. Erros de autenticação/permissão (HTTP 400, 401 ou 403) não são repetidos indefinidamente porque exigem revisar o PAT ou a conta. O PAT permanece apenas em memória e precisa ser informado novamente se a página for fechada ou recarregada.

Essa recuperação não pode obrigar o Render, o Neon ou a Deriv a ficar disponíveis; a proteção é bloquear operações enquanto a sincronização não estiver comprovada. Ela também não garante lucro nem remove o risco do martingale configurado.

## Segurança

- A aplicação aceita apenas contas DEMO na rota de autenticação de negociação.
- O PAT é transmitido via HTTPS ao backend para consultar as contas e solicitar um OTP. O código não o grava no banco, arquivo, `localStorage` ou `sessionStorage`.
- O navegador mantém o PAT apenas em memória para poder solicitar um novo OTP se a conexão cair; ao fechar a página, a memória é perdida.
- Nunca informe sua senha da Deriv. Não publique PAT, OTP, cookies ou credenciais no GitHub, nos logs ou em mensagens.
- A conta real não faz parte deste pacote.

## Testes locais do motor

Requer Python 3.10+.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
uvicorn main:app --host 0.0.0.0 --port 8000
```

O teste automatizado usa fluxos sintéticos para verificar o mecanismo de replay e a atualização temporal; isso não substitui um backtest com dados reais recebidos da Deriv. Para abrir localmente, acesse `http://localhost:8000`.

## Limitações estatísticas importantes

Even/Odd de um dígito pode ter comportamento próximo de aleatório. Uma sequência longa de pares, ímpares ou alternâncias não implica que a próxima ocorrência será diferente ou seguirá a sequência. Os indicadores servem para medir evidência histórica, não para transformar ruído em certeza. Como a compra agora segue apenas a direção emitida pela previsão, o bot pode operar mesmo quando os relatórios estatísticos ainda não demonstram vantagem.

Não sou consultor financeiro. Teste somente em DEMO e considere que uma perda é possível mesmo quando os filtros estatísticos aprovam uma entrada.


## Executar localmente no Android

Para executar o painel sem hospedagem em nuvem, consulte o [guia de instalação no Android com Termux](TERMUX_ANDROID.md). Esse modo usa SQLite local e mantém a conexão DEMO pelo navegador; não é uma hospedagem 24 horas.
