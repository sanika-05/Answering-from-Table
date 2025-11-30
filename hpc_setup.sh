#!/bin/bash

#!/bin/sh
### Set the job name (for your reference)
#PBS -N train_model
### Set the project name, your department code by default
#PBS -P cc
### Request email when job begins and ends
#PBS -m bea
### Specify email address to use for notification.
#PBS -M $USER@iitd.ac.in
####
#PBS -l select=n:ncpus=m
### Specify "wallclock time" required for this job, hhh:mm:ss
#PBS -l walltime=12:00:00

#PBS -l software=replace_with_Your_software_name
# After job starts, must goto working directory. 
# $PBS_O_WORKDIR is the directory from where the job is fired. 
echo "==============================="
echo $PBS_JOBID
cat $PBS_NODEFILE
echo "==============================="
cd $PBS_O_WORKDIR
#job 
conda init bash
source ~/.bashrc
conda activate <name of env>
conda list
echo "Acticated"
#NOTE
# The job line is an example : users need to change it to suit their applications
# The PBS select statement picks n nodes each having m free processors
# OpenMPI needs more options such as $PBS_NODEFILE