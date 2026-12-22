# Albert Einstein AI — Deriv Even/Odd

Aplicação web mobile-first para análise de contratos Digit Even / Digit Odd nos ativos sintéticos da Deriv. O motor usa seis redes neurais pequenas especializadas, um meta-agente de consenso que aprende com o erro conjunto, replay histórico walk-forward e monitoramento prequential em tempo real. A execução automática está **bloqueada para conta real** e só pode ser habilitada em uma conta demonstração.

> O nome Albert Einstein é a identidade do projeto, não uma promessa de inteligência infalível. O sistema não prevê resultados aleatórios com certeza e não garante lucro.

## Arquitetura

### Agentes especializados

Seis MLPs online independentes (19 entradas, 8 neurônios ocultos e 1 saída) analisam contextos diferentes:

- 10 ticks: microestrutura e transições imediatas.
- 25 ticks: sequências curtas.
- 50 ticks: estrutura intermediária e distribuição.
- 75 ticks: mudanças de regime e dispersão.
- 100 ticks: estabilidade e distribuição ampla.
- 1.000 ticks: contexto histórico longo, usando o máximo disponível até 1.000.

Cada rede possui máscara de características, escalas, taxa de aprendizado, regularização e momentum próprios. O resultado real do próximo tick atualiza os modelos somente depois de a previsão ter sido emitida (treinamento prequential, sem usar o alvo antecipadamente).

### Conselho Einstein

Um meta-agente logístico recebe as seis probabilidades e aprende pesos próprios para reconhecer quais agentes acrescentam informação e quais tendem a errar juntos. O conselho só recebe o rótulo real depois do tick seguinte. Sua influência cresce gradualmente com o número de feedbacks e é limitada a 35% da probabilidade combinada. A votação direcional continua exigindo pelo menos 4 de 6 agentes; a concordância não é tratada como probabilidade de vitória.

### Máquina do Tempo

1. A interface solicita até 1.000 ticks históricos da Deriv usando `ticks_history`.
2. O motor mantém os até 1.000 ticks recebidos como contexto de mercado.
3. Para priorizar a latência, o replay processa os 600 ticks mais recentes, mantendo os até 1.000 recebidos como contexto completo. Com 600 ticks disponíveis, usa 350 ticks iniciais para aquecimento/treino cronológico e avalia 250 previsões seguintes fora da amostra. Os ticks anteriores continuam disponíveis no contexto de mercado; o replay nunca excede a janela de 600 ticks.
4. Uma previsão é avaliada apenas quando o tick seguinte chega. O modelo pode aprender com resultados anteriores do teste, como faria em produção, mas nunca recebe antecipadamente o resultado que está tentando prever.
5. O relatório mostra Brier, acerto direcional, decisões 4/6 e limite inferior de Wilson de 95%. A mesma validação é atualizada depois com as últimas 250 previsões ao vivo.

O teste só é considerado aprovado se houver pelo menos 250 previsões de teste, pelo menos 100 decisões da maioria 4/6, Brier abaixo de 0,25000 e limite inferior de Wilson acima de 50%. Esses filtros são deliberadamente rigorosos. Um relatório reprovado significa **sem vantagem estatística demonstrada**, não falha do aplicativo.

### Execução e controles

- A análise de mercado é recebida em cada tick; previsões atrasadas acumuladas em lotes não são executadas retroativamente.
- A ordem usa `DIGITEVEN` ou `DIGITODD`, duração de 1 tick, depois de consultar a proposta da Deriv.
- O payout da proposta é comparado com a probabilidade estimada do lado escolhido + margem configurada.
- Uma única posição/proposta por vez, pausa após três perdas seguidas, limite de perda da sessão e martingale limitado a dois aumentos.
- O envio de proposta tem intervalo local mínimo de 2,8 segundos. Mesmo com esse limite, o contrato aberto, a rede do celular e a resposta da Deriv podem impedir uma ordem por tick.
- Ping WebSocket a cada 30 segundos, reconexão com espera exponencial, um WebSocket compartilhado e `req_id` nas chamadas.
- O projeto filtra contas demo no backend e recusa URLs WebSocket que não sejam o endpoint demo atual.

## Estrutura

```text
Albert_Einstein_Deriv/
├── main.py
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
7. Para testar ordens, abra **Conectar conta demo**, informe App ID e PAT com permissão `trade`, carregue as contas e selecione uma conta DEMO. A opção de operação automática fica desativada até ser ligada manualmente.

Se o GitHub mostrar conflito ou o Render não publicar, não apague o repositório. Confira os logs do deploy e confirme que `main.py` está na raiz e `index.html` dentro de `static/`.

## Persistência PostgreSQL externa (sem Render Disk)

O serviço Render pode continuar no plano Free. Para manter pesos e histórico entre reinicializações e deploys, configure um PostgreSQL externo e informe a URL de conexão na variável secreta `DATABASE_URL` do serviço Render.

O projeto é compatível com PostgreSQL (via Psycopg 3) e cria automaticamente duas tabelas:

- `neural_states`: um estado por identificador de cliente e ativo, contendo contexto, pesos e momentum das 18 MLPs, Conselho Einstein, bandido contextual, métricas, previsões pendentes e estado da Máquina do Tempo.
- `forecasts`: previsões, resultados reais e métricas de avaliação.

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

O bot não é um worker autônomo 24/7: a interface do celular precisa permanecer aberta e conectada para consumir ticks e enviar cada novo resultado ao motor no servidor. O Android pode suspender abas em segundo plano; mantenha o painel em primeiro plano durante uma sessão de teste.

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

Even/Odd de um dígito pode ter comportamento próximo de aleatório. Uma sequência longa de pares, ímpares ou alternâncias não implica que a próxima ocorrência será diferente ou seguirá a sequência. Os indicadores servem para medir evidência histórica, não para transformar ruído em certeza. O filtro walk-forward pode bloquear muitas ou todas as entradas quando não existe vantagem estatística comprovada.

Não sou consultor financeiro. Teste somente em DEMO e considere que uma perda é possível mesmo quando os filtros estatísticos aprovam uma entrada.
