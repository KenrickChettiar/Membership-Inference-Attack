Download the model.pt, pub.pt, priv.pt files from huggingface.
**Change the BASE variable in the Liraattack.py file. The path set currently is to our clusters working directory (since the file was executed on the cluster). Please change it to the current working directory of the system or environment you use.** 
Run the Liraattack.py file.
A submission.csv file would be generated.
Now run the task_template.py file. (Note: We have removed our API key since this is a public repo. So you'll would need to insert that before running the file.)
The code gets submitted to the server and we can see our score there.