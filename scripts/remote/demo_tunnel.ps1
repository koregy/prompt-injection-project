<#
Open the live demo that runs on the GPU PC in the laptop's browser.

  scripts/remote/demo_tunnel.ps1            # then open http://127.0.0.1:8770/
  scripts/remote/demo_tunnel.ps1 -Port 8771

Forwards the laptop's 127.0.0.1:<Port> to the same port on the GPU PC, where
WSL passes it on to demo.live. Keep the window open during the demo; Ctrl+C
closes the tunnel. Run it in PowerShell: only Windows OpenSSH can use the key agent.
#>
param([int]$Port = 8770)
"tunnel open: http://127.0.0.1:$Port/  (Ctrl+C to close)"
ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -N -L "${Port}:127.0.0.1:${Port}" gpu-agent
