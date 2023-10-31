
import os
from pathlib import Path
import subprocess


def bash_experiment():
    print("hi")
    
    # Shell = true allows for shell expansion
    subprocess.run(["echo $HOME"], shell=True)

    # The following fails because it tries to run "ls -las" as a program directly which doesn't exist
    # subprocess.run(["ls -las"], shell=False)

    # This works since it will run "ls -las" directly in the shell
    subprocess.run(["ls -las"], shell=True)
    # Equivalent to: subprocess.run("ls -las", shell=True)


    # Note that whenever shell is True, only a single string is used or if a list, the first
    # argument isu sed and subsequent ones ignored. 

    subprocess.run(["ls","echo cast"], shell=True)

    # This runs bash directly, passes the -c (command) and then runs next argument. 
    proc = subprocess.run(["/bin/bash", "-c", "ls -las", "echo fish!"], shell=False)
    # It ignores the following arguments after the "ls -las". I believe this is bash specific
    # since it does the same if I run this myself
    # https://linux.die.net/man/1/bash says they're turned into positional args

    print(f"The process ran with {proc.args}")

def main():
    subprocess.run(
        """CAT=dog 
          echo fish1 $CAT fish2""", 
        shell=True)


if __name__ == "__main__":
    # bash_experiment()
    main()