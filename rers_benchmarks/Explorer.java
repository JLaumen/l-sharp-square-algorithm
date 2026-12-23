import java.lang.reflect.Field;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

/**
 * Executes single steps of a RERS system, like the main method of its class.
 *
 * <p>Usage: {@code java Explorer <class> <comma-separated inputs>}. The numbers stand for states, in the order in which
 * they are found; 0 is the initial one.
 *
 * <p>As in getFieldValues and setFieldValues of the systems, a state consists of all fields of type int, String and
 * int[]. Copying the fields directly is much faster than converting them to a string and back. It is equivalent, as the
 * systems replace arrays, but never modify them.
 */
public class Explorer extends SystemRunner {
    private final Object system;
    private final List<Field> fields = new ArrayList<>();
    // The strings and arrays that occur as field values, and their numbers by content and by identity.
    private final List<Object> objects = new ArrayList<>();
    private final Map<Object, Integer> objectNumbers = new HashMap<>();
    private final Map<Object, Integer> objectIdentities = new IdentityHashMap<>();

    private final int[] initialValues;
    // A state is stored as the index and value of all fields that differ from the initial state.
    private final List<int[]> states = new ArrayList<>();
    private final Map<IntBuffer, Integer> stateNumbers = new HashMap<>();

    protected Explorer(String[] arguments) throws ReflectiveOperationException {
        super(arguments);
        system = constructor.newInstance();
        for (Field field : constructor.getDeclaringClass().getDeclaredFields()) {
            Class<?> type = field.getType();
            if (type != int.class && type != String.class && type != int[].class) continue;
            field.setAccessible(true);
            fields.add(field);
        }
        initialValues = currentValues();
        numberOfCurrentState();
    }

    private int numberOfObject(Object object) {
        Integer known = objectIdentities.get(object);
        if (known != null) return known;
        Object content = object instanceof int[] ? IntBuffer.wrap((int[]) object) : object;
        int number = objectNumbers.computeIfAbsent(content, key -> {
            objects.add(object);
            return objects.size() - 1;
        });
        objectIdentities.put(object, number);
        return number;
    }

    /** The values of the fields, with numbers for strings and arrays. */
    private int[] currentValues() throws IllegalAccessException {
        int[] values = new int[fields.size()];
        for (int i = 0; i < values.length; ++i) {
            Field field = fields.get(i);
            values[i] = field.getType() == int.class ? field.getInt(system) : numberOfObject(field.get(system));
        }
        return values;
    }

    private int numberOfCurrentState() throws IllegalAccessException {
        int[] values = currentValues();
        int[] state = new int[2 * values.length];
        int length = 0;
        for (int i = 0; i < values.length; ++i) {
            if (values[i] == initialValues[i]) continue;
            state[length++] = i;
            state[length++] = values[i];
        }
        state = Arrays.copyOf(state, length);
        Integer known = stateNumbers.putIfAbsent(IntBuffer.wrap(state), states.size());
        if (known != null) return known;
        states.add(state);
        return states.size() - 1;
    }

    private void restore(int number) throws IllegalAccessException {
        int[] state = states.get(number);
        for (int i = 0, next = 0; i < initialValues.length; ++i) {
            boolean differs = next < state.length && state[next] == i;
            int value = differs ? state[next + 1] : initialValues[i];
            if (differs) next += 2;
            Field field = fields.get(i);
            if (field.getType() == int.class) field.setInt(system, value);
            else field.set(system, objects.get(value));
        }
    }

    @Override
    protected Object prepare(int state) throws ReflectiveOperationException {
        restore(state);
        return system;
    }

    @Override
    protected int target(int state, int input) throws ReflectiveOperationException {
        return numberOfCurrentState();
    }

    public static void main(String[] arguments) throws Exception {
        new Explorer(arguments).answerRequests();
    }
}
