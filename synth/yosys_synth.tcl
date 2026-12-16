# =============================================================================
# File        : synth/yosys_synth.tcl
# Project     : RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse
# Track       : [HW] Partner A - Logic Synthesis & PPA Evaluation
# Description : Open-source Yosys synthesis script for cell-count and area
#               estimation. Uses Sky130 Liberty when SKY130_LIB is defined;
#               falls back to generic CMOS standard cells otherwise.
# Usage       : yosys -c synth/yosys_synth.tcl
# =============================================================================

yosys -import

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize [file join $script_dir ..]]
set rtl_dir    [file join $repo_root rtl]
set build_dir  [file join $script_dir build]

file mkdir $build_dir

set rtl_files [list \
    [file join $rtl_dir mac_pe.sv] \
    [file join $rtl_dir mac_array_4x4.sv] \
    [file join $rtl_dir scratchpad_mem.sv] \
    [file join $rtl_dir post_process.sv] \
    [file join $rtl_dir rocc_ai_accel.sv] \
]

foreach f $rtl_files {
    read_verilog -sv $f
}

# Elaborate and synthesize top-level RoCC accelerator
synth -top rocc_ai_accel

# Technology mapping: Sky130 Liberty if available, else generic CMOS
if {[info exists ::env(SKY130_LIB)] && [file exists $::env(SKY130_LIB)]} {
    set lib $::env(SKY130_LIB)
    puts "INFO: Mapping to Sky130 Liberty: $lib"
    dfflibmap -liberty $lib
    abc -liberty $lib
    tee -o [file join $build_dir synth_stat.rpt] stat -liberty $lib
} else {
    puts "INFO: SKY130_LIB not set; mapping to generic CMOS cells."
    abc -g cmos
    tee -o [file join $build_dir synth_stat.rpt] stat
}

opt_clean -purge
write_verilog -noattr [file join $build_dir rocc_ai_accel_netlist.v]
write_json [file join $build_dir rocc_ai_accel_synth.json]
