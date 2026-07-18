#!/bin/bash
echo "=== install nmap if needed ==="
command -v nmap >/dev/null || sudo apt-get install -y nmap >/dev/null
echo "=== ping sweep + ARP ==="
sudo nmap -sn 192.168.1.0/24
echo
echo "=== neigh table ==="
ip neigh show | sort
echo
echo "=== probe HTTP on live hosts (80) ==="
for ip in $(ip neigh show | awk '/lladdr/{print $1}'); do
  code=$(curl -s -m 2 -o /tmp/http_$ip.body -w '%{http_code}' "http://$ip/" || echo fail)
  title=$(grep -aoiE '<title>[^<]+' /tmp/http_$ip.body 2>/dev/null | head -1)
  server=$(grep -ai '^Server:' /tmp/http_$ip.hdr 2>/dev/null | head -1)
  curl -s -m 2 -D /tmp/http_$ip.hdr -o /tmp/http_$ip.body "http://$ip/" >/dev/null 2>&1 || true
  server=$(awk 'BEGIN{IGNORECASE=1} /^Server:/{print; exit}' /tmp/http_$ip.hdr 2>/dev/null)
  loc=$(awk 'BEGIN{IGNORECASE=1} /^Location:/{print; exit}' /tmp/http_$ip.hdr 2>/dev/null)
  title=$(grep -aoiE '<title>[^<]+' /tmp/http_$ip.body 2>/dev/null | head -1)
  echo "$ip -> $code $server $loc $title"
done
echo
echo "=== MAC 68:15:79 (BrosTrend OUI) ==="
ip neigh show | grep -i '68:15:79' || true
arp -an 2>/dev/null | grep -i '68:15:79' || true
