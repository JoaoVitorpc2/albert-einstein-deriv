# Migração do Albert Einstein AI para Oracle Cloud

Esta configuração substitui o serviço web do Render e o worker separado por uma VM Oracle. Ela executa FastAPI/painel, server_runner.py, PostgreSQL local persistente e Caddy com HTTPS automático.

O banco Neon é copiado para PostgreSQL local antes de iniciar a aplicação. O instalador cria um backup e compara as tabelas públicas e suas quantidades de linhas entre origem e destino. O projeto Neon não é apagado.

## Recursos Oracle

No Free Tier, escolha a forma Ampere A1 Flex marcada como ALWAYS FREE, com no máximo 2 OCPUs e 12 GB de RAM no total da tenancy. Crie a VM na região principal (home region) da conta, com Ubuntu Server 22.04 ou 24.04, boot volume de pelo menos 47 GB e IPv4 público.

A Oracle informa que a capacidade A1 pode não estar disponível quando você tentar provisionar. A Oracle também pode recuperar instâncias Always Free consideradas ociosas: durante sete dias, os critérios publicados incluem CPU no percentil 95 abaixo de 20%, rede abaixo de 20% e, para A1, memória abaixo de 20%. Não gere tráfego artificial para contornar essa política; acompanhe a VM e use-a legitimamente. O Free Tier não oferece SLA de produção.

- Recursos Always Free: https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm
- Primeiro servidor Linux: https://docs.oracle.com/en-us/iaas/Content/Compute/tutorials/first-linux-instance/overview.htm
- Criar instância: https://docs.oracle.com/en-us/iaas/Content/Compute/Tasks/launchinginstance.htm

Não selecione formas pagas nem amplie recursos para fora dos limites Always Free.

## Rede e HTTPS

O painel precisa de HTTPS. Não publique diretamente em HTTP nem exponha portas internas 8000 ou 5432.

1. Atribua IPv4 público à VM e use uma subnet pública com Internet Gateway.
2. Na Security List ou Network Security Group da VCN, permita TCP 22 somente do seu IP administrativo, e TCP 80 e 443 para 0.0.0.0/0.
3. No provedor DNS, crie um hostname com registro A apontando para o IPv4 público. Pode usar domínio próprio ou subdomínio gratuito de DNS dinâmico, como DuckDNS: https://www.duckdns.org/.
4. Aguarde a resolução DNS. O Caddy solicita e renova o certificado TLS automaticamente se o hostname resolver para a VM e as portas TCP 80/443 estiverem acessíveis.

O hostname precisa estar pronto antes do instalador. Para DuckDNS, crie um subdomínio, configure o IPv4 Oracle no registro A e use o nome completo terminado em duckdns.org.

## Dados e chaves necessários

Antes de iniciar, tenha:
1. A connection string Direct do Neon (não a variante -pooler), somente para backup e cópia.
2. A variável secreta RUNNER_ENCRYPTION_KEY original do Render.
3. Acesso SSH à VM Oracle.

Não envie connection string, chave Fernet, PAT, OTP, senha ou chave SSH pelo chat. O instalador pede a URL Direct e a chave Fernet sem ecoá-las na tela. Os segredos são gravados em arquivo local com permissão 600. A nova RUNNER_INTERNAL_SECRET e a senha do PostgreSQL local são geradas automaticamente.

A chave Fernet original é importante: o PostgreSQL contém PATs criptografados por ela. Uma chave nova não consegue decifrar esses dados. Se não conseguir recuperar a chave original, pare antes da migração; será preciso aceitar reconectar manualmente a conta DEMO após a cópia, sem recuperar os tokens antigos.

## Instalação

Depois de criar a VM, conectar por SSH como usuário ubuntu e apontar o DNS:

~~~bash
curl -fsSL https://raw.githubusercontent.com/JoaoVitorpc2/albert-einstein-deriv/main/scripts/oracle-install.sh -o /tmp/oracle-install.sh
sudo bash /tmp/oracle-install.sh
~~~

O instalador instala Docker, baixa o repositório público, cria credenciais locais, gera backup Neon, restaura no PostgreSQL Oracle, compara contagens de linhas e inicia API, worker e Caddy. O backup fica em /opt/albert-einstein-deriv/backups/neon-before-oracle.dump.

Se a comparação falhar, a instalação para e o Neon original continua intacto. Não ative a automação enquanto houver divergência.

## Verificação após instalação

Abra o endereço HTTPS informado pelo instalador. Em /api/health, confirme:
- status = ok;
- database_backend = postgresql;
- server_runner_available = true;
- prediction_storage.database_connected = true.

Os containers web, db, worker e caddy devem aparecer como running. O worker começa pausado; conecte a conta DEMO e ative a automação manualmente no painel. O modo real continua indisponível.

A API e o worker usam o mesmo motor neural e o mesmo PostgreSQL local. O volume postgres-data preserva pesos, previsões, auditorias e sessões financeiras após reinicializações. Mantenha o backup e o banco Neon como cópia de segurança até confirmar o novo ambiente.

## Atualizações futuras

~~~bash
sudo bash /opt/albert-einstein-deriv/scripts/oracle-update.sh
~~~

O script faz pull fast-forward da branch main, reconstrói as imagens e reinicia os containers. Não execute docker compose down -v: isso apagaria os volumes persistentes do PostgreSQL.

## Diagnóstico

~~~bash
cd /opt/albert-einstein-deriv
sudo docker compose --env-file .env -f deploy/oracle-compose.yml ps
sudo docker compose --env-file .env -f deploy/oracle-compose.yml logs --tail=100 web worker db caddy
~~~

Não publique logs que possam conter dados privados. Não exponha as portas 8000 ou 5432 à internet.

Docker usa restart: unless-stopped e inicia os containers após reinicialização da VM. O worker procura sessões persistidas e respeita o estado salvo; operações ainda exigem autorização explícita pelo painel.

## Limitações

Always Free não significa disponibilidade ininterrupta. A Oracle pode não ter capacidade A1 no momento da criação e pode recuperar máquinas consideradas ociosas; não há SLA de produção. Faça backups externos periódicos e acompanhe o uso no Console Oracle.

A migração exige que o titular crie a conta/VM, aceite os termos, configure a rede e forneça acesso SSH. Essas ações não podem ser feitas pelo repositório GitHub. O código e os scripts ficam preparados para concluir a instalação quando a VM e o acesso estiverem prontos.
