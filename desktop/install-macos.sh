#!/bin/bash
# Install a local macOS build independently of the checkout and its permissions.
set -euo pipefail
cd "$(dirname "$0")/.."
support="$HOME/Library/Application Support/Telos Desktop"
app="desktop/src-tauri/target/debug/bundle/macos/Télos Desktop.app"
[[ "$(uname)" == Darwin && -x .venv/.python-runtime/bin/python3.13 ]] || {
  echo "Requires the macOS project environment with embedded Python 3.13." >&2
  exit 1
}
mkdir -p "$support/Workspace/data" "$support/Workspace/datasets" "$HOME/Applications"
if [[ ! -d "$support/runtime" ]]; then
  stage=$(mktemp -d "$support/staging.XXXXXXXX")
  cp -cR .venv "$stage/runtime" || cp -R .venv/. "$stage/runtime/"
  mv "$stage/runtime" "$support/runtime"
  rmdir "$stage"
fi
runtime="$support/runtime"
site="$runtime/lib/python3.13/site-packages"
sed -i '' "s|^home = .*|home = $runtime/.python-runtime/bin|" "$runtime/pyvenv.cfg"
rm -f "$site/_editable_impl_telos_ml.pth"
mkdir -p "$site/telos"
rsync -a --exclude '__pycache__' --exclude '*.pyc' telos/ "$site/telos/"
(cd "$support/Workspace" && "$runtime/bin/python" -I -m telos.desktop_schema >/dev/null)
if [[ "${1:-}" != --runtime-only ]]; then
  [[ -d "$app" ]]
  ditto "$app" "$HOME/Applications/Télos Desktop.app"
fi
