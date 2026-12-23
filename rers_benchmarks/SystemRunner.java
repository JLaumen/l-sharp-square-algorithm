import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.lang.reflect.Constructor;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;

/**
 * Runs inputs on a RERS system in this process, instead of in a new process per step.
 *
 * <p>For every line with numbers on the standard input, the program prints one line per number with the legal inputs as
 * {@code <input index>:<target>}, where the target is -1 if the bug is reached. Subclasses decide what the numbers
 * stand for; 0 is the initial state or the empty word.
 */
abstract class SystemRunner {
    private static final int BUG = -1;

    protected final Constructor<?> constructor;
    protected final Method calculateOutput;
    protected final String[] inputs;
    private final PrintStream answers = new PrintStream(System.out, false);
    private final ByteArrayOutputStream systemOutput = new ByteArrayOutputStream();

    /** The arguments are the name of the class of the system and its inputs, separated by commas. */
    protected SystemRunner(String[] arguments) throws ReflectiveOperationException {
        Class<?> systemClass = Class.forName(arguments[0]);
        inputs = arguments[1].split(",");
        constructor = systemClass.getDeclaredConstructor();
        constructor.setAccessible(true);
        calculateOutput = systemClass.getDeclaredMethod("calculateOutput", String.class);
        calculateOutput.setAccessible(true);
        System.setOut(new PrintStream(systemOutput, true));
    }

    /** Returns a system to which the next input can be given. */
    protected abstract Object prepare(int number) throws ReflectiveOperationException;

    /** Returns the number of the result after giving the input to the system prepared for the given number. */
    protected abstract int target(int number, int input) throws ReflectiveOperationException;

    /** Returns the result that is printed for a legal input. */
    protected String result(int number, int input, boolean bug) throws ReflectiveOperationException {
        return String.valueOf(bug ? BUG : target(number, input));
    }

    private String successors(int number) throws ReflectiveOperationException {
        StringBuilder line = new StringBuilder();
        for (int input = 0; input < inputs.length; ++input) {
            Object system = prepare(number);
            systemOutput.reset();
            try {
                calculateOutput.invoke(system, inputs[input]);
            } catch (InvocationTargetException exception) {
                if (exception.getCause() instanceof IllegalArgumentException) continue;  // Illegal input.
                throw exception;
            }
            // Errors.java prints this for the bug of the benchmark only.
            boolean bug = systemOutput.size() > 0 && systemOutput.toString().lines().anyMatch("error"::equals);
            line.append(input).append(':').append(result(number, input, bug)).append(' ');
        }
        return line.toString();
    }

    protected void answerRequests() throws IOException, ReflectiveOperationException {
        BufferedReader requests = new BufferedReader(new InputStreamReader(System.in));
        for (String request; (request = requests.readLine()) != null;) {
            for (String number : request.split(" ")) answers.println(successors(Integer.parseInt(number)));
            answers.flush();
        }
    }
}
