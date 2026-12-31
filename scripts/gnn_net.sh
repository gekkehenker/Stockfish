#!/bin/sh
# Puts the default graph net into src/, called by make. The nets are in this repository on a branch of their own, "nets", so that
# clones and merges of the code stay small. The number in the name is the start of the file's SHA-256.
#   ../scripts/gnn_net.sh pairnet19-0123456789ab.net

net=$1
sum=$( (command -v sha256sum >/dev/null 2>&1 && echo "sha256sum") ||
  (command -v shasum >/dev/null 2>&1 && echo "shasum -a 256"))

# Whether file $1 holds the net that its name promises
good() {
  [ -s "$1" ] || return 1
  [ -z "$sum" ] && return 0
  start=$($sum "$1" | cut -c 1-12)
  case "$net" in
    *-"$start".net) return 0 ;;
  esac
  return 1
}

if good "$net"; then
  echo "Existing $net validated"
  exit 0
fi

echo "Taking $net from the branch \"nets\""
remote=$(git remote 2>/dev/null | head -n 1)
for from in refs/heads/nets "refs/remotes/$remote/nets" FETCH_HEAD; do
  if [ "$from" = FETCH_HEAD ]; then
    git fetch --depth 1 "$remote" nets || break
  fi
  if git show "$from:$net" >"$net.part" 2>/dev/null && good "$net.part"; then
    mv "$net.part" "$net"
    exit 0
  fi
done

>&2 echo "Could not find $net. Put the file into src/, or fetch the branch \"nets\" of this repository."
exit 1
