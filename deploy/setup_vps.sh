#!/usr/bin/env bash
# Cai dat tren VPS Ubuntu 22.04/24.04 moi (1 vCPU, 2GB RAM la du khi RERANKER_BACKEND=jina/none).
# Cach dung:  sudo DOMAIN=chat.tenmien.vn EMAIL=ban@gmail.com bash deploy/setup_vps.sh
# Truoc do: tro ban ghi A cua DOMAIN ve IP VPS, va tao file .env trong thu muc repo.
set -euo pipefail
: "${DOMAIN:?Thieu DOMAIN}"; : "${EMAIL:?Thieu EMAIL}"
cd "$(dirname "$0")/.."
[ -f .env ] || { echo "Chua co .env - copy tu .env.example va dien khoa truoc"; exit 1; }
grep -q '^SECRET_KEY=.\+' .env || sed -i "s/^SECRET_KEY=.*/SECRET_KEY=$(openssl rand -hex 32)/" .env
grep -q '^ADMIN_API_KEY=.\+' .env || sed -i "s/^ADMIN_API_KEY=.*/ADMIN_API_KEY=$(openssl rand -hex 24)/" .env
sed -i "s|^PUBLIC_BASE_URL=.*|PUBLIC_BASE_URL=https://$DOMAIN|; s/^TRUST_PROXY=.*/TRUST_PROXY=1/" .env

apt-get update -y
apt-get install -y docker.io docker-compose-plugin nginx certbot python3-certbot-nginx ufw
systemctl enable --now docker

# Chi mo cong ra ngoai qua nginx; app nghe 127.0.0.1
sed -i 's/"8000:8000"/"127.0.0.1:8000:8000"/' docker-compose.yml
docker compose up -d --build

sed "s/chat.tenmien.vn/$DOMAIN/" deploy/nginx.conf > /etc/nginx/sites-available/chatbot
ln -sf /etc/nginx/sites-available/chatbot /etc/nginx/sites-enabled/chatbot
rm -f /etc/nginx/sites-enabled/default
nginx -t && systemctl reload nginx
certbot --nginx -d "$DOMAIN" -m "$EMAIL" --agree-tos --non-interactive --redirect

ufw allow OpenSSH && ufw allow 'Nginx Full' && ufw --force enable

# Sao luu DB + du lieu shop moi dem, giu 14 ban
cat > /etc/cron.daily/chatbot-backup <<CRON
#!/bin/sh
mkdir -p /root/backups
docker run --rm -v \$(docker volume ls -q | grep chatdata | head -1):/data -v /root/backups:/b alpine \
  tar czf /b/chatbot-\$(date +%F).tgz -C /data .
ls -1t /root/backups/chatbot-*.tgz | tail -n +15 | xargs -r rm
CRON
chmod +x /etc/cron.daily/chatbot-backup

sleep 5
echo "== Xong. Kiem tra: https://$DOMAIN/chat  |  https://$DOMAIN/admin.html"
echo "== Khoa admin shop demo (chi in 1 lan):"
docker compose logs chatbot | grep -o 'sk_shop_[A-Za-z0-9_-]*' | head -1
echo "== ADMIN_API_KEY (X-Super-Key) nam trong .env"
