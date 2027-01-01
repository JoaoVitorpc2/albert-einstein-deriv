# Albert Einstein AI no Android (Termux)

Este modo executa o painel e o motor neural no próprio celular, sem Render, Oracle Cloud, VPS ou PostgreSQL pago.

## O que funciona neste modo

- Painel web e API neural local.
- Histórico de previsões, pesos e estado neural gravados no armazenamento privado do Termux.
- Análise pública de ticks.
- Conexão de uma conta **DEMO** da Deriv pelo navegador do celular.
- Operações de demonstração enquanto o painel e o servidor local estiverem ativos.

## Limitações importantes

- Este não é um servidor 24 horas. O bot depende do celular ligado, do Termux ativo e do navegador conectado à Deriv.
- O Android/Samsung pode suspender processos em segundo plano. Desativar a otimização de bateria reduz o risco, mas não garante execução contínua.
- Não há worker em nuvem neste modo. Fechar o Termux, reiniciar o telefone ou o Android encerrar o processo interrompe a sessão.
- O servidor escuta somente em 127.0.0.1, isto é, fica acessível apenas no próprio celular.
- Use somente uma conta **DEMO**. O projeto continua bloqueado para conta real.

## 1. Instalar o Termux

Instale o Termux pela página oficial do F-Droid:

https://f-droid.org/packages/com.termux/

Também é possível obter as versões oficiais pela página de releases do projeto:

https://github.com/termux/termux-app/releases

Use uma única origem para o Termux e seus complementos. Não misture APKs de origens diferentes, pois as assinaturas podem não ser compatíveis.

## 2. Preparar o projeto

Abra o Termux e execute estes comandos, um bloco por vez:

~~~bash
pkg update -y && pkg upgrade -y
pkg install -y git
git clone https://github.com/JoaoVitorpc2/albert-einstein-deriv.git
cd albert-einstein-deriv
bash scripts/termux-install.sh
~~~

O instalador configura Python, dependências nativas e o ambiente virtual. Ele usa SQLite local; não configure DATABASE_URL neste modo.

## 3. Iniciar o painel

Sempre que for usar o bot, abra o Termux e execute:

~~~bash
cd ~/albert-einstein-deriv
bash scripts/termux-start.sh
~~~

Não feche essa tela. Depois, abra o Chrome no mesmo telefone e acesse:

http://127.0.0.1:8000

Se a porta 8000 já estiver ocupada, inicie com outra porta:

~~~bash
bash scripts/termux-start.sh 8001
~~~

Nesse caso, abra http://127.0.0.1:8001.

## 4. Conectar à Deriv

No painel local:

1. Abra **Conectar conta demo**.
2. Informe o App ID da sua aplicação Deriv.
3. Informe um PAT da Deriv com permissão necessária para operar.
4. Carregue as contas e selecione explicitamente uma conta **DEMO**.
5. Conecte e confirme que o saldo exibido é virtual.
6. Só então teste a automação DEMO.

O modo local usa a conexão DEMO pelo navegador; não usa o worker remoto. Não coloque token, senha ou segredo no GitHub, em arquivos do projeto ou nesta documentação. Não envie suas credenciais pelo chat.

### Manter somente uma aba do painel conectada

O navegador usa um identificador neural persistente para recuperar o histórico. Por isso, mantenha **uma única aba** de `http://127.0.0.1:8000` conectada à Deriv por vez. Abas adicionais podem disputar a mesma sequência e provocar ressincronizações.

A interface reserva a sessão ao vivo com o bloqueio de abas do navegador. Se outra aba já estiver controlando o fluxo, a nova conexão será recusada com um aviso. Feche as abas duplicadas e continue na aba que já estiver conectada; não tente iniciar uma segunda conexão DEMO.

## 5. Evitar que o Android suspenda o Termux

No Android/Samsung, abra as informações do aplicativo Termux e, em Bateria, escolha a opção que permita uso sem restrições ou em segundo plano (o nome pode variar conforme a versão).

Durante o teste, mantenha o Termux aberto em segundo plano e evite forçar o fechamento do aplicativo. O Android ainda pode encerrar processos por gerenciamento de memória ou bateria.

## 6. Encerrar e iniciar novamente

Para parar o servidor, volte ao Termux e pressione **CTRL+C**.

Para iniciar em outra ocasião:

~~~bash
cd ~/albert-einstein-deriv
bash scripts/termux-start.sh
~~~

Os arquivos do motor neural ficam em:

$HOME/.local/share/albert-einstein-ai/

Essa pasta é separada do código baixado do GitHub, então atualizar o repositório não substitui o banco SQLite nem o arquivo de estado neural. Desinstalar o Termux pode apagar esses dados; faça cópias de segurança se forem importantes.

## 7. Recuperar o histórico que estava no Render

O SQLite do Termux é um banco novo e não contém automaticamente as previsões que ficaram no PostgreSQL/Neon usado pelo Render. Para trazer o histórico antigo (incluindo milhares de previsões, resultados financeiros e pesos):

1. Pare o servidor com **CTRL+C**.
2. Instale o cliente PostgreSQL uma única vez:

~~~bash
pkg install postgresql
~~~

3. Execute o importador:

~~~bash
cd ~/albert-einstein-deriv
.venv/bin/python scripts/import_render_history_to_termux.py
~~~

4. Quando solicitado, cole no próprio Termux a connection string **externa/DIRECT** do PostgreSQL antigo do Render ou Neon. A entrada fica oculta e não é enviada ao ChatGPT. Não use uma URL interna que só funciona dentro da rede Render.
5. O importador mostra os identificadores de sessão e a contagem de previsões. Escolha o identificador que contém seu histórico (por exemplo, o que mostra aproximadamente 11 mil previsões). Se houver só um, ele será selecionado automaticamente.
6. O script cria um backup do SQLite atual e importa previsões, resultados financeiros e estado neural somente dessa sessão. Ele não apaga o banco antigo e não importa PATs nem sessões de autenticação.
7. Ao terminar, inicie o servidor e atualize o painel:

~~~bash
bash scripts/termux-start.sh
~~~

O painel procura automaticamente o identificador de sessão antigo com mais previsões para o ativo selecionado. Assim, os registros importados deixam de ficar invisíveis por causa do novo identificador criado pelo Chrome no endereço local.

O importador não inventa histórico: se o banco de origem não tiver a tabela `forecasts` ou estiver vazio, ele informará isso. Mantenha a connection string apenas no Termux e guarde o backup que o script criar em `~/.local/share/albert-einstein-ai/`.

## 8. Atualizar o código

Com o servidor parado:

~~~bash
cd ~/albert-einstein-deriv
git pull --ff-only origin main
bash scripts/termux-install.sh
~~~

Depois, inicie novamente com bash scripts/termux-start.sh.

## Diagnóstico rápido

- **ModuleNotFoundError:** execute novamente bash scripts/termux-install.sh.
- **Falha ao compilar pydantic-core:** confirme que o instalador terminou pkg install rust binutils clang make e tente novamente com o Termux atualizado.
- **Página não abre:** confirme que o servidor continua ativo e use exatamente o endereço e a porta mostrados no Termux.
- **Erro de conexão com a Deriv:** confira App ID, PAT e permissões; selecione apenas conta DEMO.
- **Dados não aparecem após reiniciar:** confirme que você voltou a abrir o painel no mesmo endereço local. O armazenamento do navegador é separado por origem.

## 9. Exportar e sincronizar diagnósticos locais

A API de diagnóstico é somente leitura e responde apenas a conexões locais (127.0.0.1/::1). Ela seleciona a sessão neural atual mais recente e gera um relatório com estado do motor, votos, métricas dos seis agentes, latência e as últimas previsões. O relatório não inclui PAT, OTP, senha, ID da sessão do navegador, identificadores de conta nem saldo; também não oferece comandos de negociação.

Depois que a alteração estiver integrada à branch main, atualize o projeto com o servidor parado:

~~~bash
cd ~/albert-einstein-deriv
git pull --ff-only origin main
bash scripts/termux-install.sh
~~~

Mantenha o servidor ativo na primeira sessão do Termux. Abra outra sessão/aba do Termux e execute:

~~~bash
cd ~/albert-einstein-deriv
bash scripts/termux-diagnostics.sh
~~~

O comando consulta http://127.0.0.1:8000/api/local-diagnostics e salva o JSON em:

~/.local/share/albert-einstein-ai/diagnostics/latest.json

Esse primeiro comando é local: não envia nada à internet. Se iniciou o painel em outra porta, informe-a, por exemplo:

~~~bash
bash scripts/termux-diagnostics.sh --url http://127.0.0.1:8001
~~~

### Enviar o relatório para o GitHub privado

Crie no GitHub um repositório separado, por exemplo albert-einstein-deriv-diagnostics, e marque-o como **Private**. Depois crie um Fine-grained Personal Access Token limitado somente a esse repositório, com permissão **Contents: Read and write**. A permissão de metadados de leitura é necessária para o script verificar se o repositório é privado.

No Termux, execute:

~~~bash
bash scripts/termux-diagnostics.sh --upload JoaoVitorpc2/albert-einstein-deriv-diagnostics
~~~

O script solicitará o token com entrada oculta. O token é usado somente em memória durante o envio; não é gravado em arquivo, no relatório, no repositório do bot nem enviado ao ChatGPT. O sincronizador recusa destinos públicos e atualiza somente diagnostics/latest.json no repositório privado.

Nunca cole esse token no chat. Depois do primeiro envio, autorize o conector GitHub a ler o repositório privado de diagnósticos para que os relatórios possam ser consultados nesta conversa.

