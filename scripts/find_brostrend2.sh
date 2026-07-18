#!/bin/bash
echo "=== camera/BrosTrend MAC host HTTP/HTTPS ==="
for ip in 192.168.1.26 192.168.1.114; do
  echo "-- $ip"
  for port in 80 443 8080 8443; do
    timeout 2 bash -c "echo >/dev/tcp/$ip/$port" 2>/dev/null && echo "  $port open" || true
  done
  curl -s -m 3 -D - -o /tmp/b.body "http://$ip/" 2>&1 | head -20
  echo
  curl -s -m 3 -o /dev/null -w "login.html:%{http_code}\n" "http://$ip/login.html"
done

echo "=== scan all discovered hosts for GoAhead/BrosTrend login ==="
HOSTS=$(sudo nmap -sn 192.168.1.0/24 2>/dev/null | awk '/Nmap scan report/{print $NF}' | tr -d '()')
for ip in $HOSTS 192.168.1.26 192.168.1.114; do
  code=$(curl -s -m 2 -o /tmp/t.body -w '%{http_code}' "http://$ip/login.html" || echo 000)
  if [ "$code" != "000" ] && [ "$code" != "000fail" ]; then
    title=$(grep -aoiE '<title>[^<]+' /tmp/t.body 2>/dev/null | head -1)
    echo "$ip/login.html -> $code $title"
    head -c 200 /tmp/t.body; echo
  fi
done

echo "=== Netgear attached devices page (best effort) ==="
# Many Netgear Genie pages need auth; try unauthenticated endpoints
curl -s -m 5 "http://192.168.1.1/attached_devices_add.htm" | head -c 500; echo
curl -s -m 5 "http://192.168.1.1/" | grep -aoiE 'BrosTrend|extender|68:15:79|192\.168\.1\.1[0-9]+' | head
