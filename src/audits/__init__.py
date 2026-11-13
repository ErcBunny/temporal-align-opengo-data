"""The audit of each dataset, a package per dataset on the shared audit_core; src/run_audit.py dispatches to the
package's run module (usage and main()) by the config's audit: key. The shared learned L/R model is prepared
separately by src/train_lr.py and src/lr_train/; the inference audits only consume its bundle."""

# The audits src/run_audit.py dispatches to, by the audit: key of their config (their config's file name too, by
# convention: cfg/audit_<name>.yaml). Each package's run.py holds its main(); this tuple is only the registry.
AUDITS = ('castellaz', 'gaitvibe', 'hgom', 'humaps', 'imbalansense', 'kedl', 'prism', 'step2motion',
          'underpressure', 'wgpd', 'whip', 'wipperman')
