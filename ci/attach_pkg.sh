#!/usr/bin/env bash
# Attach a package to a GitHub release.
#
#   bash ci/attach_pkg.sh v2.0.0 build/chat/IV0000-....pkg station-3b-2.0.0-full.pkg
#
# GitHub refuses an asset of more than 2 GiB, and the all-in-one packages are bigger than that (2.06 GiB for the 3B,
# about 4.4 GiB for the 9B Swarm), so a package that big goes up as 1900 MiB parts, and the lines that join them back
# are written to pkg-parts.txt for the release notes.
set -euo pipefail
tag=${1:?a release tag}
file=${2:?a package}
name=${3:?the name it gets, .pkg and all}
size=$(stat -c %s "$file")
sha=$(sha256sum "$file" | cut -d' ' -f1)
limit=$((2 * 1024 * 1024 * 1024))
mkdir -p /tmp/rel
echo "$name is $size B ($((size / 1048576)) MiB); GitHub allows $limit B an asset"
if [ "$size" -le "$limit" ]; then
  cp "$file" "/tmp/rel/$name"
  gh release upload "$tag" "/tmp/rel/$name" --clobber
else
  rm -f "/tmp/rel/$name".part*
  split -b 1900M -d "$file" "/tmp/rel/$name.part"
  for part in "/tmp/rel/$name".part*; do
    echo "  $(stat -c %s "$part") B in $(basename "$part")"
    gh release upload "$tag" "$part" --clobber
  done
  count=$(ls "/tmp/rel/$name".part* | wc -l)
  {
    echo ""
    echo "**\`$name\`** is $((size / 1048576)) MiB and GitHub stops at 2 GiB an asset, so it is here as $count parts,"
    echo "1900 MiB each. Join them back on your PC:"
    echo ""
    echo '```'
    echo "cat $name.part* > $name"
    echo "sha256sum $name"
    echo "$sha"
    echo '```'
    echo ""
    echo "The joined file is the package as it was built: copy it to the console as it is."
  } >> pkg-parts.txt
fi
gh release view "$tag" --json assets --jq '.assets[] | "\(.name) \(.size)"'
