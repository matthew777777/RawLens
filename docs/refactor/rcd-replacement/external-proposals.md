# External actions — review draft only

> Repository context: [current source state](../../CURRENT_STATE.md). This audit, plan or evidence records its original scope; historical defaults, results and pending work do not establish current app behavior.

No remote actions authorized or executed by this replacement implementation.
The completed history/removal work in ../issue1-removal.md is not repeated.

## Candidate release notes (not ready to publish)

The source includes an attributed RawTherapee-based FP32 RCD validation route,
with independent Vulkan storage/scheduling and Android integration. Public video
choices remain MHC and Super pixel while Android acceptance is deferred. Packing
experiments were measured including overhead; no mobile performance is claimed.
Still-photo development is preserved. Source/license records and numerical reports
are under docs/refactor/rcd-replacement/ and tools/demosaic/photo-rcd/.

## Publication checklist when acceptance is complete

1. Keep old affected APKs withdrawn; do not republish their draft assets.
2. Complete named-device quality, cadence and thermal acceptance at all three
   mandatory modes. Freeze the exact source tree and build parameters afterward.
3. Build with the existing production signing key and frozen version; inspect the
   newly signed packages and replace verification hashes with actual release hashes.
   Current Android Debug-signed verification APKs must not be uploaded as upgrades.
4. Prepare an exact upload list from fresh package inventories: APKs, matching
   mapping/source artifacts, attribution and corresponding source. Obtain explicit
   user authorization before upload/publication or editing any release record.
5. Review hosted-copy/support handling separately using the existing factual
   removal report. No new history rewrite is proposed or needed by this milestone.

## Candidate issue update (not sent)

“The disputed runtime/source dependency was removed as documented in the removal
report. Work on an attributed public-source replacement now has pinned sources,
license notices and reproducible host numerical tests. The internal replacement
is not yet qualified for Android recording, and the mandatory performance gates
remain open. We have not represented this as strict clean-room development or
as legal clearance. Previously distributed or third-party-hosted copies remain
separate matters.”

Before sending any issue response, update the statement to the actual accepted
implementation and request explicit authorization. Qualified legal review of
provenance, license obligations and the existing dispute remains advisable before
making a clearance/resolution claim. This draft itself supplies no such opinion.
