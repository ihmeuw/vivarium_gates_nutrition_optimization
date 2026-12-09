**11.8 - 12/09/26**

 - Import vivarium-inputs and vivarium-gbd-access from their new paths,
   ``vivarium.inputs`` and ``vivarium.gbd_access``, and require vivarium-inputs 10
   and vivarium-gbd-access 9

**11.7 - 12/07/26**

 - Accept uv 0.13.6 or newer, instead of exactly 0.13.6

**11.6 - 12/02/26**

 - Build the environment as a ``.venv`` from ``uv.lock`` with ``make build-env``,
   instead of conda and ``environment.sh``
 - Install only some extras with ``make build-env extras=<a,b>``, in place of
   ``make install ENV_REQS=...``
 - Build in Jenkins from ``uv.lock``

**11.5.3 - 12/02/26**

 - Pin vivarium-inputs below 10.0.0 and vivarium-gbd-access below 9.0.0

**11.5.2 - 12/02/26**

 - Stop the pregnancy initializer writing the event time and count columns, which
   vivarium-engine 6.2.0 rejects

**11.5.1 - 11/24/26**

 - Run tests on the slurm agent so that the e2e test runs in CI

**11.5 - 11/23/26**

 - Match the model template's ``Makefile`` and ``pyproject.toml``
 - Build one environment for simulations and artifacts
 - Move to vivarium_gbd_access 8.0, vivarium_inputs 9.2, numpy 2,
   vivarium_cluster_tools 5, and vivarium-psimulate 1
 - Move to pandas 3, vivarium_gbd_access 8.1, and vivarium_inputs 9.3

**11.4 - 11/20/26**

 - Build all locations in parallel through jobmon in ``make_artifacts -l all``
 - Add ``--resume`` to rerun only the locations that did not finish

**11.3 - 10/28/26**

 - Require vivarium-engine 6 and vivarium_cluster_tools 4.8.0 for the cluster extra

**11.2 - 10/20/26**

 - Use the pytest-vivarium plugin for the shared test options and markers


**11.1 - 10/16/26**

 - Migrate artifact building off ``get_draws`` to vivarium_gbd_access 7 and vivarium_inputs 9: LBWSG birth exposure, hemoglobin exposure and relative risk, and the maternal disorders and anemia YLD rates now come through the shared functions, and the release-33 hemoglobin exposure standard deviation is read from the central comp draws under ``/mnt/team/simulation_science/pub/data/hemoglobin_release33``
 - Adopt the shared environment tooling; raise the floors to vivarium-engine 5.11.0 and vivarium-public-health 6.6.4
 - Remove the unfinished background morbidity feature and describe every pipeline producer and modifier
 - Fix a duplicated ``location`` index level in the population structure under pandas 2


**11.0 - 3/26/24**

 - Update to 2021 data for Ethiopia, bug-fix changes to pregnancy observation, changes to stratification (anemia by pregnancy state and pregnancy transitions by pregnancy outcomes), temporary removal of the IFA scenario, and removal of background morbidity.

**1.0.3 - 3/12/24**

 - Update Mortality observer to incorporate update in VPH Mortality Observer

**1.0.2 - 03/11/24**

 - Remove universal BEP scenario and targeted BEP/no MMS scenario and include universal IFA scenario and targeted BEP/IFA scenario

**1.0.1 - 10/02/23**

 - Refactor to use vivarium Components

**1.0.0 - 09/18/23**

 - Release to 1.0.0 with Wave 1 production runs
